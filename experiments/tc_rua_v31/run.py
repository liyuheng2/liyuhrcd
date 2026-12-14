import os, json, time, sys
from pathlib import Path
import numpy as np
from model import Model, t, log, MODES, LEVELS, utility, avg, dual

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("RUA_DATA", ROOT / "data/features"))
DEV = "cuda" if t.cuda.is_available() else "cpu"
SETS = "ch_sims cmu_mosi mintrec meld_small iemocap uci_har".split()
SEEDS = (42, 43, 44)
CONDITIONS = "clean noise20 noise50 noise90 all90 missing occlude cross".split()


def load(name, evaluation="test"):
    if evaluation not in ("test", "val"):
        raise ValueError("evaluation must be test or val")
    parts = []
    ids = []
    for split in ("train", "test", "val"):
        with np.load(
            (Path(os.environ.get("MINT_DATA", DATA)) if name == "mintrec" else DATA)
            / name
            / (split + ".npz")
        ) as d:
            ids.append(set(d["ids"].tolist()))
            if split not in ("train", evaluation):
                continue
            m = t.tensor(d["mask"], device=DEV).float()
            y = t.tensor(d["y"], device=DEV).long()
            assert m.sum(1).min() > 0 and len(ids[-1]) == len(y)
            x = [
                t.tensor(d["x" + str(i)], device=DEV).float() for i in range(m.size(1))
            ]
            parts.append((x, m, y))
    assert sum(map(len, ids)) == len(set.union(*ids)), "split ID overlap"
    for i, v in enumerate(parts[0][0]):
        sd, mu = t.std_mean(v[parts[0][1][:, i].bool()], 0)
        for xx, mm, _ in parts:
            xx[i] = ((xx[i] - mu) / sd.clamp_min(1e-6)) * mm[:, i, None]
            assert xx[i].isfinite().all()
    return parts


def scores(p, y):
    k = p.size(1)
    conf, pred = p.max(1)
    cm = t.bincount(y * k + pred, minlength=k * k).view(k, k)
    ok = (y == pred).float()
    bins = (conf * 10).long().clamp_max(9)
    ece = t.zeros(10, device=DEV).scatter_add_(0, bins, conf - ok).abs().sum() / len(y)
    brier = (
        (p.square().sum(1) + 1 - 2 * p.gather(1, y[:, None]).flatten()).mean().item()
    )
    return dict(
        brier=brier,
        acc=ok.mean().item(),
        f1=(2 * cm.diag() / (cm.sum(0) + cm.sum(1)).clamp_min(1)).mean().item(),
        nll=-log(p.gather(1, y[:, None])).mean().item(),
        ece=ece.item(),
    )


@t.no_grad()
def evaluate(net, test, seed):
    net.eval()
    x, m, y = test
    t.manual_seed(seed + 10000)
    eps = [t.randn_like(v) for v in x]
    idx = t.multinomial(m, 1)
    one = t.zeros_like(m).scatter_(1, idx, 1) * (m.sum(1, True) > 1)
    # Draw donors within the specified split. Labels are never model inputs.
    donors = []
    for j, v in enumerate(x):
        ix = t.arange(len(y), device=DEV)
        for c in y.unique():
            rows = (y == c) & one[:, j].bool()
            pool = t.where((y != c) & m[:, j].bool())[0]
            ix[rows] = pool[t.randint(len(pool), (int(rows.sum()),), device=DEV)]
        donors.append(v[ix])
    results = {}
    for condition in CONDITIONS:
        mask = m - one if condition == "missing" else m
        a = {"noise20": 0.2, "noise50": 0.5, "noise90": 0.9, "all90": 0.9}.get(
            condition, 0
        )
        noise = (m if condition == "all90" else one) * a
        xx = [
            (v + e * noise[:, i, None]) * mask[:, i, None]
            for i, (v, e) in enumerate(zip(x, eps))
        ]
        if condition == "occlude":
            xx = [v * (1 - one[:, j, None] * (eps[j] > 0)) for j, v in enumerate(x)]
        if condition == "cross":
            xx = [
                t.where(one[:, j, None].bool(), donors[j], v) for j, v in enumerate(x)
            ]
        p, _, aux = net(xx, mask)
        assert p.isfinite().all() and (p.sum(1) - 1).abs().max() < 1e-4
        s = scores(p, y)
        if net.mode == "rib":
            _, l, pv, _, _ = net.encode(xx)
            target = utility(pv, l, mask, y)
            s["utility_kl"] = avg(
                (target * (log(target) - log(aux["qu"]))).sum(1), mask.sum(1) > 1
            ).item()
            s["uniform_kl"] = avg(
                (target * (log(target) + log(mask.sum(1, True)))).sum(1),
                mask.sum(1) > 1,
            ).item()
            s["gate"] = avg(aux["gate"].flatten(), mask.sum(1) > 1).item()
            if not (mask.sum(1) > 1).any():
                for field in ("utility_kl", "uniform_kl", "gate"):
                    del s[field]
            s.update(
                {"direct_" + k: v for k, v in scores(dual(pv, l, aux["qu"]), y).items()}
            )
            s.update({"switch_" + k: v for k, v in scores(aux["uniform"], y).items()})
        if "ro" in aux and condition not in ("cross", "occlude", "missing"):
            # Reference targets computed after inference for diagnostic metrics only.
            h0, d0 = net.encode(x)[-2:]
            i, j = net.pairs
            pm = mask[:, i] * mask[:, j]
            target = (1 - h0[:, i]) * (1 - h0[:, j]) * d0
            for key, err, valid in [
                ("o", aux["ro"] - noise, mask),
                ("a", aux["dh"] - (aux["h"] - h0), mask),
                ("c", aux["normal"] - target, pm),
            ]:
                err = err[valid.bool()]
                if err.numel():
                    s["mae_" + key] = err.abs().mean().item()
                    s["rmse_" + key] = err.square().mean().sqrt().item()
            if "energy" not in aux:  # v2 uses a different observation path.
                results[condition] = s
                continue
            s["const_o"] = avg((0.4 - noise).abs(), mask).item()
            s["energy_mae"] = avg((aux["energy"] - noise).abs(), mask).item()
            s["const_a"] = avg((aux["h"] - h0).abs(), mask).item()
            s["const_c"] = avg(target.abs(), pm).item()
            s["current_c"] = avg((aux["current"] - target).abs(), pm).item()
            if condition.startswith("noise"):
                # Within each eligible sample, compare the perturbed view with each clean peer.
                delta = (one * aux["ro"]).sum(1, True) - aux["ro"]
                peer = (mask - one) * (one.sum(1, True) > 0)
                s["ordering"] = avg(
                    (delta > 0).float() + 0.5 * (delta == 0), peer
                ).item()
                s["o_noisy"] = avg(aux["ro"], one).item()
                s["o_clean"] = avg(aux["ro"], peer).item()
            s["shift"] = (
                (aux["w"] - mask / mask.sum(1, True)).abs().sum(1).mean().item()
            )
        results[condition] = s
    return results


def run(name, parts, mode, seed, evaluator=evaluate, *, legacy=False):
    start = time.time()
    (x, m, y), test = parts
    t.manual_seed(seed)
    dims = [v.size(1) for v in x]
    if legacy:
        from previous_v2 import Model as V2

        if mode not in ("uniform", "full"):
            raise ValueError(mode)
        net = V2(dims, int(y.max()) + 1, mode).to(DEV)
    else:
        net = Model(dims, int(y.max()) + 1, mode).to(DEV)
        net.fit_stats(x, m)
    opt = t.optim.Adam(net.parameters())
    main_rng = t.Generator(device=DEV).manual_seed(seed)
    warm_rng = t.Generator(device=DEV).manual_seed(seed + 5000)
    levels = t.tensor(LEVELS, device=DEV)
    batch = 256 if len(y) < 2000 else (1024 if len(y) < 20000 else 4096)
    for epoch in range(40):
        stage = 1 if epoch < 5 else 2 if epoch < 10 else 3
        if legacy and mode == "uniform" and stage == 2:
            continue
        if epoch in (5, 10):
            for module in (net.adapters, net.enc, net.cls):
                module.requires_grad_(stage != 2)
            net.emb.requires_grad_(stage != 2)
        rng = warm_rng if stage == 2 else main_rng
        for b in t.randperm(len(y), generator=rng, device=DEV).split(batch):
            clean = [v[b] for v in x]
            mask = m[b]
            noise = levels[t.randint(4, mask.shape, generator=rng, device=DEV)] * mask
            xx = [
                v + t.randn(v.shape, device=DEV, generator=rng) * noise[:, i, None]
                for i, v in enumerate(clean)
            ]
            opt.zero_grad(set_to_none=True)
            _, loss, _ = net(xx, mask, y[b], clean, noise, stage)
            loss.backward()
            opt.step()
    result = evaluator(net, test, seed)
    if mode == "rib":
        folder = ROOT / "weights"
        folder.mkdir(exist_ok=True)
        t.save(
            dict(
                dims=[v.size(1) for v in x],
                classes=int(y.max()) + 1,
                state=net.state_dict(),
            ),
            folder / f"{name}-{seed}.pt",
        )
    print(
        name,
        mode,
        seed,
        round(result.get("clean", result)["acc"], 4),
        round(time.time() - start, 2),
        flush=True,
    )
    return result


def main(modes):
    print(t.__version__, DEV, flush=True)
    dest = ROOT / "results"
    dest.mkdir(exist_ok=True)
    for name in SETS:
        parts = load(name)
        for seed in SEEDS:
            for mode in modes:
                path = dest / f"{name}-{mode}-{seed}.json"
                if not path.exists():
                    result = run(name, parts, mode, seed)
                    tmp = path.with_suffix(".tmp")
                    tmp.write_text(json.dumps(result, allow_nan=False))
                    tmp.replace(path)
        del parts


if __name__ == "__main__":
    import runpy

    runpy.run_path(str(ROOT / "audit.py"), run_name="__main__")
    modes = sys.argv[1:] or MODES
    assert set(modes) <= set(MODES)
    main(modes)
