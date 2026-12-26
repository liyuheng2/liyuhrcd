"""Fixed-seed batch training. No selection of coefficients or checkpoints."""
import argparse
import hashlib
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch as t

from model import MODES as OURS, Model, features

ROOT = Path(__file__).resolve().parent
DATASETS = ("m3ed", "crema_d", "msp_improv", "samsemo", "msp_podcast", "cmu_mosei4",
            "scene15", "caltech101", "cub", "animal", "aloi", "nus")
SEEDS = (42, 43, 44)
BASE = ("tmc", "pdf", "corim")
MODES = ("full", *BASE, *OURS[1:])


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def version(mode):
    scripts = ["train.py", "model.py"]
    if mode in BASE:
        scripts.append("baselines.py")
    return hashlib.sha256("".join(sha(ROOT / p) for p in scripts).encode()).hexdigest()


def parse():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=os.environ.get("S12_DATA"))
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    ap.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    ap.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--device", default="cuda" if t.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if args.data is None:
        ap.error("Supply --data or S12_DATA (parent of the twelve dataset folders)")
    args.out.mkdir(parents=True, exist_ok=True)
    t.set_num_threads(4)
    return args


def model(dims, k, mode, device):
    if mode in BASE:
        from baselines import Baseline
        net = Baseline(dims, k, mode)
    else:
        net = Model(dims, k, beta=1., gamma=1., mode=mode)
        net.checked = True  # features() validated every mask before sampling
    return net.to(device)


def case(name, mode, seed):
    return f"{name}-{seed}-{mode}"


def signature(name, mode, seed, digest):
    return dict(dataset=name, mode=mode, seed=seed, train_sha=digest, code_sha=version(mode))


def verify(ck, meta):
    if any(ck[key] != val for key, val in meta.items()):
        raise ValueError(f"Cache mismatch, use a fresh --out folder. {meta}")


def fit(batch_data, mode, seed, device):
    x, m, y, stats = batch_data
    dims, k = [v.shape[1] for v in x], int(y.max()) + 1
    if y.shape != (len(m),) or y.min() < 0 or y.unique().numel() != k:
        raise ValueError("Invalid training labels")
    t.manual_seed(seed)
    net = model(dims, k, mode, device).train()
    opt = t.optim.Adam(net.parameters(), lr=.001)
    main = t.Generator(device=device).manual_seed(seed)
    warm = t.Generator(device=device).manual_seed(seed + 5000)
    levels = t.tensor([0., .2, .5, .9], device=device)
    batch = 256 if len(m) < 2000 else (4096 if len(m) >= 20000 else 1024)
    losses = []
    for epoch in range(1, 41):
        stage = 1 if epoch <= 5 else 2 if epoch <= 10 else 3
        if stage == 2 and mode in (*BASE, "uniform"):
            continue
        if mode not in BASE:
            net.set_stage(stage)
        rng = warm if stage == 2 else main
        for b in t.randperm(len(y), device=device, generator=rng).split(batch):
            ref, mask = [v[b] for v in x], m[b]
            noise = levels[t.randint(4, mask.shape, device=device, generator=rng)] * mask
            now = [v + t.randn(v.shape, device=device, generator=rng) * noise[:, i, None]
                   for i, v in enumerate(ref)]
            opt.zero_grad(set_to_none=True)
            if mode in BASE:
                _, loss, _ = net(now, mask, y[b], epoch if epoch <= 5 else epoch - 5)
            else:
                _, loss, _ = net(now, mask, y[b], ref, stage)
                if mode == "no_ib" and stage == 2:
                    continue  # consume the same posterior noise, do not optimize
            losses.append(loss.detach())
            loss.backward()
            opt.step()
    trace = t.stack(losses).cpu()
    state = net.cpu().state_dict()
    if not trace.isfinite().all() or not all(v.isfinite().all() for v in state.values()):
        raise FloatingPointError(f"Nonfinite loss or state in {mode} seed {seed}")
    return dict(state=state, stats=stats, dims=dims, classes=k, batch=batch,
                beta=1. if mode in OURS else None, gamma=1. if mode in OURS else None,
                epochs=35 if mode in (*BASE, "uniform", "no_ib") else 40,
                steps=len(losses), last=float(trace[-1]), params=sum(v.numel() for v in net.parameters()),
                torch=str(t.__version__), device=str(device))


def train(args):
    start = perf_counter()
    total = len(args.datasets) * len(args.seeds) * len(args.modes)
    i = cached = 0
    for name in args.datasets:
        path = args.data / name / "train.npz"
        digest = sha(path)
        data = None
        for seed in args.seeds:
            for mode in args.modes:
                i += 1
                job = case(name, mode, seed)
                file = args.out / (job + ".pt")
                meta = signature(name, mode, seed, digest)
                if file.exists():
                    verify(t.load(file, map_location="cpu", weights_only=True), meta)
                    cached += 1
                    continue
                if data is None:
                    data = features(path, args.device)
                t0 = perf_counter()
                ck = fit(data, mode, seed, args.device)
                sec = perf_counter() - t0
                tmp = file.with_suffix(f".{os.getpid()}.tmp")
                t.save(dict(**meta, **ck, seconds=sec), tmp)
                os.replace(tmp, file)
                print(f"{i}/{total} {job} {sec:.2f}s loss={ck['last']:.5f} elapsed={perf_counter()-start:.1f}s", flush=True)
        del data
    print(f"Training verified {i}/{total} including {cached} previously saved", flush=True)


if __name__ == "__main__":
    train(parse())
