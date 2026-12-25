"""35 classifier updates in epochs plus five frozen-backbone warmup epochs."""

import json, hashlib, os, runpy, time
from pathlib import Path
import torch as t
import numpy as np


def log(x):
    return x.clamp_min(1e-8).log()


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


