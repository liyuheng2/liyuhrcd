"""Use the saved v3.1 models. prepare_stats() needs train files once.
predict() uses only an input feature list, mask, model weights and training moments.
"""

from pathlib import Path
import json
import numpy as np
import torch as t
from run import ROOT, DATA, SETS, SEEDS, DEV
from ib_audit import restore
import os


def prepare_stats():
    for name in SETS:
        base = Path(os.environ.get("MINT_DATA", DATA)) if name == "mintrec" else DATA
        with np.load(base / name / "train.npz") as a:
            m = t.as_tensor(a["mask"], device=DEV).bool()
            stats = []
            for i in range(m.size(1)):
                x = t.as_tensor(a["x" + str(i)], device=DEV).float()
                sd, mu = t.std_mean(x[m[:, i]], 0)
                stats.append((mu.cpu(), sd.clamp_min(1e-6).cpu()))
        t.save(stats, ROOT / "weights" / f"{name}-standardizer.pt")


@t.inference_mode()
def predict(name, seed, features, mask):
    if name not in SETS or seed not in SEEDS:
        raise ValueError("Unknown dataset or seed")
    stats = t.load(
        ROOT / "weights" / f"{name}-standardizer.pt",
        map_location=DEV,
        weights_only=True,
    )
    m = t.as_tensor(mask, dtype=t.float32, device=DEV)
    if m.ndim != 2 or m.shape[1] != len(stats) or len(features) != len(stats):
        raise ValueError(
            "Expected a [batch, views] mask and one feature matrix per view"
        )
    if ((m != 0) & (m != 1)).any() or (m.sum(1) < 1).any():
        raise ValueError("Use a binary mask with at least one active view per row")
    x = []
    for j, (vec, (mu, sd)) in enumerate(zip(features, stats)):
        v = t.as_tensor(vec, dtype=t.float32, device=DEV)
        if v.shape != (len(m), len(mu)):
            raise ValueError("Check feature dimensions")
        v = t.where(m[:, j, None].bool(), (v - mu) / sd, 0.0)
        if not v.isfinite().all():
            raise ValueError("Non-finite input in active view")
        x.append(v)
    net = restore(name, seed)
    p, _, a = net(x, m)
    i, j = net.pairs
    pairmask = m[:, i] * m[:, j]
    return dict(
        prob=p,
        label=p.argmax(1),
        weight=a["w"],
        utility=a["qu"],
        gate=a["gate"],
        O=a["ro"] * m,
        A=a["ra"] * m,
        delta_H=a["dh"] * m,
        confidence=p.amax(1),
        C=a["rc"] * pairmask,
        normal=a["normal"] * pairmask,
        pairs=net.pairs,
        mask=m,
        pairmask=pairmask,
    )


def verify():
    for name in SETS:
        base = Path(os.environ.get("MINT_DATA", DATA)) if name == "mintrec" else DATA
        with np.load(base / name / "test.npz") as a:
            mask = a["mask"]
            features = [a["x" + str(j)] for j in range(mask.shape[1])]
            for seed in SEEDS:
                output = predict(name, seed, features, mask)
                acc = (output["label"].cpu().numpy() == a["y"]).mean()
                expected = json.loads(
                    (ROOT / "results" / f"{name}-rib-{seed}.json").read_text()
                )
                assert abs(acc - expected["clean"]["acc"]) < 1e-6
        print(name, "all three checkpoints verified")


if __name__ == "__main__":
    prepare_stats()
    verify()
