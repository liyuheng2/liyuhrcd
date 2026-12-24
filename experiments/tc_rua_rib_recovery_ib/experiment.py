"""35 classifier updates in epochs plus five frozen-backbone warmup epochs."""

import json, hashlib, os, runpy, time
from pathlib import Path
import torch as t
import numpy as np
from model import Model, log, MODES

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("RUA_DATA", ROOT / "data/features"))
DEV = "cuda" if t.cuda.is_available() else "cpu"
SETS = "ch_sims cmu_mosi mintrec meld_small iemocap uci_har".split()
SEEDS = (42, 43, 44, 45, 46, 47)
CONDITIONS = "clean noise20 noise50 noise90 all90 missing occlude cross".split()
BUDGETS = (35,)


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def load(name, part="val"):
    folder = (
        Path(os.environ.get("MINT_DATA", DATA)) if name == "mintrec" else DATA
    ) / name
    splits = []
    for split in ("train", part):
        with np.load(folder / (split + ".npz")) as data:
            m = t.tensor(data["mask"], device=DEV).float()
            y = t.tensor(data["y"], device=DEV).long()
            assert ((m == 0) | (m == 1)).all() and m.sum(1).min() > 0
            x = [t.tensor(data[f"x{i}"], device=DEV).float() for i in range(m.size(1))]
            splits.append((x, m, y))
    x, m, y = splits[0]
    stats = []
    for i, v in enumerate(x):
        sd, mu = t.std_mean(v[m[:, i].bool()], 0)
        sd = sd.clamp_min(1e-6)
        stats.append((mu.cpu(), sd.cpu()))
        for xx, mm, _ in splits:
            xx[i] = ((xx[i] - mu) / sd) * mm[:, i, None]
            assert xx[i].isfinite().all()
    return (*splits, stats)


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
        aurc=(
            (1 - ok)[conf.argsort(descending=True, stable=True)].cumsum(0).double()
            / t.arange(1, len(y) + 1, device=DEV)
        )
        .mean()
        .item(),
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
        p, _, _ = net(xx, mask)
        assert p.isfinite().all() and (p.sum(1) - 1).abs().max() < 1e-4
        s = scores(p, y)
        results[condition] = s
    return results


def train(d, train_data, seed, stats, source, mode, beta=1.0, gamma=1.0):
    x, m, y = train_data
    t.manual_seed(seed)
    dims = [u.size(1) for u in x]
    k = int(y.max()) + 1
    net = Model(dims, k, mode, beta, gamma).to(DEV)
    opt = t.optim.Adam(net.parameters())
    main = t.Generator(device=DEV).manual_seed(seed)
    warm = t.Generator(device=DEV).manual_seed(seed + 5000)
    levels = t.tensor([0.0, 0.2, 0.5, 0.9], device=DEV)
    batch = 256 if len(y) < 2000 else 1024
    history = []
    for epoch in range(1, 41):
        stage = 1 if epoch <= 5 else (2 if epoch <= 10 else 3)
        net.set_stage(stage)
        rng = warm if stage == 2 else main
        epoch_loss = t.zeros((), device=DEV)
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
            epoch_loss += len(b) * loss.detach()
        if not epoch_loss.isfinite():
            raise FloatingPointError((d, seed, epoch))
        history.append(epoch_loss.item() / len(y))
        if epoch - 5 in BUDGETS:
            dest = ROOT / "weights" / f"{d}-{mode}-{seed}.pt"
            assert all(p.isfinite().all() for p in net.parameters())
            tmp = dest.with_suffix(".tmp")
            t.save(
                dict(
                    dataset=d,
                    mode=mode,
                    beta=beta,
                    gamma=gamma,
                    state=net.state_dict(),
                    stats=stats,
                    classes=k,
                    dims=dims,
                    seed=seed,
                    classifier_epochs=epoch - 5,
                    epochs=epoch,
                    train_loss=history,
                    source=source,
                ),
                tmp,
            )
            tmp.replace(dest)


def restore(file, device=DEV):
    obj = t.load(file, map_location=device, weights_only=True)
    net = Model(obj["dims"], obj["classes"], obj["mode"], obj["beta"], obj["gamma"]).to(
        device
    )
    net.load_state_dict(obj["state"], strict=True)
    return net.eval(), obj


def sources():
    return {
        f: digest(ROOT / f) for f in ["features.sha256", "model.py", "experiment.py"]
    }


def main(modes=MODES, seeds=SEEDS, beta=1.0, gamma=1.0):
    runpy.run_path(str(ROOT / "audit.py"))
    for name in ("weights", "validation"):
        (ROOT / name).mkdir(exist_ok=True)
    print(t.__version__, DEV, modes, seeds, flush=True)
    source = sources()
    for d in SETS:
        tr, val, stats = load(d)
        for seed in seeds:
            for mode in modes:
                start = time.perf_counter()
                stem = f"{d}-{mode}-{seed}"
                path = ROOT / "weights" / (stem + ".pt")
                dest = ROOT / "validation" / (stem + ".json")
                if not path.exists():
                    train(d, tr, seed, stats, source, mode, beta, gamma)
                net, obj = restore(path)
                if (obj["beta"], obj["gamma"]) != (beta, gamma):
                    raise ValueError(
                        "Choose a new run folder when changing beta or gamma"
                    )
                assert obj["source"] == source
                assert (obj["dataset"], obj["seed"], obj["mode"]) == (d, seed, mode)
                if dest.exists():
                    assert json.loads(dest.read_text())["checkpoint"] == digest(path)
                    continue
                metrics = evaluate(net, val, seed)
                r = dict(
                    dataset=d,
                    seed=seed,
                    mode=mode,
                    beta=beta,
                    gamma=gamma,
                    checkpoint=digest(path),
                    source=source,
                    n=len(val[2]),
                    params=sum(p.numel() for p in net.parameters()),
                    validation=metrics,
                )
                tmp = dest.with_suffix(".tmp")
                tmp.write_text(json.dumps(r, indent=2, allow_nan=False))
                tmp.replace(dest)
                print(
                    stem,
                    round(metrics["clean"]["acc"], 5),
                    r["params"],
                    round(time.perf_counter() - start, 2),
                    flush=True,
                )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--gamma", type=float, default=1.0)
    args = parser.parse_args()
    main(args.modes, args.seeds, args.beta, args.gamma)
