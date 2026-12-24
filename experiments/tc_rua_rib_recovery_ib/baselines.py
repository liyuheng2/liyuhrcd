"""Train five comparison models and score them with the shared evaluation protocol."""

import csv
import math
import runpy

import torch as t
from torch import nn

import corim
import experiment as ex
import pdf_fusion
import tmc
from fresh.h33 import Model as H33
from v2_model import Model as V2

FUSION = {"tmc": tmc, "pdf": pdf_fusion, "corim": corim}
MODES = ("H33", "v2", *FUSION)


class Baseline(nn.Module):
    """Apply an external fusion objective to the shared v2 classifier."""

    def __init__(self, dims, classes, mode):
        super().__init__()
        base = V2(dims, classes, "full")
        self.adapters, self.emb = base.adapters, base.emb
        self.enc, self.cls = base.enc, base.cls
        algorithm = FUSION[mode]
        self.fuse = algorithm.forward
        self.extra = (
            algorithm.make_extra(dims, 64, classes)
            if hasattr(algorithm, "make_extra")
            else None
        )

    def forward(self, x, mask, y=None, epoch=1):
        h = self.enc(t.stack([a(v) for a, v in zip(self.adapters, x)], 1) + self.emb)
        p, loss = self.fuse(self.cls(h), h, mask, y, epoch, self.training, self.extra)
        return p, loss, {}


def fit(train, mode, seed):
    x, m, y = train
    t.manual_seed(seed)
    dims, classes = [v.size(1) for v in x], int(y.max()) + 1
    if mode == "H33":
        net = H33(dims, classes, mode)
    elif mode == "v2":
        net = V2(dims, classes, "full")
    else:
        net = Baseline(dims, classes, mode)
    net.to(ex.DEV)
    opt = t.optim.Adam(net.parameters())
    main = t.Generator(device=ex.DEV).manual_seed(seed)
    warm = t.Generator(device=ex.DEV).manual_seed(seed + 5000)
    levels = t.tensor([0.0, 0.2, 0.5, 0.9], device=ex.DEV)
    batch = 256 if len(y) < 2000 else 1024
    if mode != "H33" and len(y) >= 20000:
        batch = 4096
    # All methods receive 35 classifier epochs with identical main RNG streams.
    # H33 and v2 have five additional frozen-classifier epochs on a separate RNG.
    for epoch in range(1, 36 if mode in FUSION else 41):
        stage = 1 if epoch <= 5 else 2 if epoch <= 10 else 3
        if mode in FUSION:
            stage = 3
        elif mode == "H33":
            net.set_stage(stage)
        elif epoch in (6, 11):
            for module in (net.adapters, net.enc, net.cls, net.emb):
                module.requires_grad_(stage != 2)
        rng = warm if stage == 2 else main
        total = t.zeros((), device=ex.DEV)
        for b in t.randperm(len(y), generator=rng, device=ex.DEV).split(batch):
            clean, mask = [v[b] for v in x], m[b]
            noise = levels[t.randint(4, mask.shape, generator=rng, device=ex.DEV)] * mask
            xx = [
                v + t.randn(v.shape, generator=rng, device=ex.DEV) * noise[:, i, None]
                for i, v in enumerate(clean)
            ]
            opt.zero_grad(set_to_none=True)
            if mode in FUSION:
                _, loss, _ = net(xx, mask, y[b], epoch)
            else:
                _, loss, _ = net(xx, mask, y[b], clean, noise, stage)
            loss.backward()
            opt.step()
            total += loss.detach() * len(b)
        if not total.isfinite():
            raise FloatingPointError((mode, seed, epoch))
    return net.eval()


def main(datasets=ex.SETS, seeds=ex.SEEDS):
    datasets, seeds = tuple(datasets), tuple(seeds)
    if set(datasets) == set(ex.SETS):
        runpy.run_path(str(ex.ROOT / "audit.py"))
    rows = []
    for dataset in datasets:
        train, test, _ = ex.load(dataset, "test")
        val = ex.load(dataset, "val")[1]
        for seed in seeds:
            for mode in MODES:
                net = fit(train, mode, seed)
                params = sum(p.numel() for p in net.parameters())
                for split, part in (("test", test), ("val", val)):
                    n = len(part[2])
                    for c, v in ex.evaluate(net, part, seed).items():
                        if not all(map(math.isfinite, v.values())):
                            raise FloatingPointError((dataset, seed, mode, split, c))
                        rows.append(dict(
                            dataset=dataset, seed=seed, mode=mode, condition=c,
                            n=n, split=split, acc=100 * round(n * v["acc"]) / n,
                            f1=100 * v["f1"], ece=100 * v["ece"], nll=v["nll"],
                            brier=v["brier"], aurc=100 * v["aurc"], params=params,
                        ))
                print(dataset, seed, mode, len(rows), flush=True)
    assert len(rows) == len(datasets) * len(seeds) * len(MODES) * 2 * len(ex.CONDITIONS)
    dest = ex.ROOT / "baseline" / "scores.csv"
    dest.parent.mkdir(exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(dest)


if __name__ == "__main__":
    main()
