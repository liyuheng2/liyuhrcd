import os, json, time, sys
from pathlib import Path
import numpy as np
from model import Model, t, log

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("RUA_DATA", ROOT / "data/features"))
DEV = "cuda" if t.cuda.is_available() else "cpu"
SETS = "ch_sims cmu_mosi mintrec meld_small iemocap uci_har".split()
BASE = "uniform early prob logit entropy gate pdf tmc gbaf dbf corim".split()
ABL = "fixed shuffle_e explicit latent fixed_uniform no_rua no_ib no_c no_residual isolated cls_only risk_only flat semantic".split()
MODES = ["full"] + BASE + ABL
SEEDS = (42, 43, 44)
CONDITIONS = "clean noise20 noise50 noise90 all90 missing occlude cross".split()


def load(name):
    parts = []
    ids = []
    for split in ("train", "test", "val"):
        with np.load(
            (Path(os.environ.get("MINT_DATA", DATA)) if name == "mintrec" else DATA)
            / name
            / (split + ".npz")
        ) as d:
            ids.append(set(d["ids"].tolist()))
            if split == "val":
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
    # Draw donors within the test split only. No test labels enter the model.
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
        if net.mode == "full":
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
                if net.mode == "no_c" and key == "c":
                    continue
                err = err[valid.bool()]
                if err.numel():
                    s["mae_" + key] = err.abs().mean().item()
                    s["rmse_" + key] = err.square().mean().sqrt().item()
            s["shift"] = (
                (aux["w"] - mask / mask.sum(1, True)).abs().sum(1).mean().item()
            )
        results[condition] = s
    return results


def run(name, parts, mode, seed, evaluator=evaluate):
    start = time.time()
    (x, m, y), test = parts
    t.manual_seed(seed)
    net = Model([v.size(1) for v in x], int(y.max()) + 1, mode).to(DEV)
    opt = t.optim.Adam(net.parameters())
    main_rng = t.Generator(device=DEV).manual_seed(seed)
    warm_rng = t.Generator(device=DEV).manual_seed(seed + 5000)
    levels = t.tensor([0.0, 0.2, 0.5, 0.9], device=DEV)
    batch = 256 if len(y) < 2000 else (1024 if len(y) < 20000 else 4096)
    for epoch in range(40):
        stage = 1 if epoch < 5 else 2 if epoch < 10 else 3
        if mode in BASE and stage == 2:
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
    modes = sys.argv[1:] or MODES
    assert set(modes) <= set(MODES)
    main(modes)
