"""Fit a physical single-output model for every dataset and seed."""
from pathlib import Path
import json
import os
import runpy
import time
import torch
import numpy as np

import protocol as p
from model import fit

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "weights"
SEEDS = (*p.SEEDS, 48, 49, 50)


def sources():
    return {f: p.digest(ROOT / f) for f in
            ("features.sha256", "model.py", "train.py", "protocol.py", "audit.py")}


def raw_data(name, split):
    base = Path(os.environ.get("MINT_DATA", p.DATA)) if name == "mintrec" else p.DATA
    with np.load(base / name / (split + ".npz"), allow_pickle=False) as data:
        m = torch.tensor(data["mask"], dtype=torch.float32, device=p.DEV)
        y = torch.tensor(data["y"], dtype=torch.long, device=p.DEV)
        x = [torch.tensor(data[f"x{i}"], dtype=torch.float32, device=p.DEV)
             for i in range(m.size(1))]
    if any(not v.isfinite().all() for v in x):
        raise ValueError(f"{name}/{split}: all features must be finite")
    return x, m, y


def path_for(name, seed):
    return WEIGHTS / f"{name}-no_delta-{seed}.pt"


def read_checked(name, seed, signature):
    path = path_for(name, seed)
    obj = torch.load(path, map_location="cpu", weights_only=True)
    assert obj["source"] == signature and obj["mode"] == "no_delta"
    assert (obj["dataset"], obj["seed"], obj["epochs"]) == (name, seed, 40)
    assert (obj["beta"], obj["gamma"]) == (1., 1.)
    assert obj["state"]["read.weight"].shape == (1, 16)
    assert obj["state"]["posterior.2.weight"].shape == (32, 64)
    assert all(v.isfinite().all() for v in obj["state"].values())
    return obj


def main():
    if not __debug__:
        raise RuntimeError("Use Python without -O to keep validation enabled")
    runpy.run_path(str(ROOT / "audit.py"))
    WEIGHTS.mkdir(exist_ok=True)
    signature = sources()
    runs = []
    print("Training", torch.__version__, p.DEV, "seeds", SEEDS, flush=True)
    for name in p.SETS:
        x, mask, y = raw_data(name, "train")
        assert torch.equal(y.unique(), torch.arange(int(y.max()) + 1, device=p.DEV))
        for seed in SEEDS:
            path = path_for(name, seed)
            start = time.monotonic()
            new = not path.exists()
            if new:
                net, stats = fit(x, mask, y, seed=seed, beta=1., gamma=1.)
                meta = dict(dataset=name, seed=seed, mode="no_delta", source=signature,
                            state=net.state_dict(), stats=stats, dims=[v.size(1) for v in x],
                            classes=int(y.max())+1, epochs=40, classifier_epochs=35,
                            beta=1., gamma=1., torch=str(torch.__version__), device=p.DEV)
                tmp = path.with_suffix(".tmp")
                torch.save(meta, tmp)
                tmp.replace(path)
            obj = read_checked(name, seed, signature)
            row = dict(dataset=name, seed=seed, sha256=p.digest(path),
                       params=sum(v.numel() for v in obj["state"].values()))
            runs.append(row)
            print(f"{len(runs):02}/{len(p.SETS)*len(SEEDS)}", path.stem,
                  "fitted" if new else "verified", round(time.monotonic()-start,2), flush=True)
    dest = ROOT / "training.json"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(source=signature, runs=runs), indent=2), encoding="utf8")
    tmp.replace(dest)


if __name__ == "__main__":
    main()
