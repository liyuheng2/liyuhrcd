"""Verify raw input predictions, control scores and denominators before packaging."""

from collections import defaultdict
import json, csv
from pathlib import Path
from statistics import mean
import os, math
import numpy as np
from predict import predict
from experiment import SETS, SEEDS, DATA, DEV, ROOT
from aggregate import read, GROUPS, CONDS, KEYS, EXTERNAL, INTERNAL


def verify():
    all_rows = read("trials.csv")
    assert len(all_rows) == 9216, len(all_rows)
    clean = {}
    sums = defaultdict(list)
    for r in all_rows:
        if r["split"] != "test":
            continue
        for c in (r["condition"], "avg8"):
            for k in KEYS:
                sums[r["group"], r["mode"], c, k].append(float(r[k]))
        if r["condition"] == "clean" and r["mode"] == "repair" and r["group"] == "main":
            clean[r["dataset"], int(r["seed"])] = r
    delta = 0
    for r in read("summary.csv"):
        if r["dataset"] != "avg" or r["split"] != "test":
            continue
        for k in KEYS:
            seq = sums[r["group"], r["mode"], r["condition"], k]
            assert len(seq) == (8 if r["condition"] == "avg8" else 1) * 6 * int(
                r["seeds"]
            )
            delta = max(delta, abs(mean(seq) - float(r[k])))
    assert delta < 1e-9
    ncheck = 0
    max_diff = 0
    for d in SETS:
        path = Path(os.environ.get("MINT_DATA", DATA)) if d == "mintrec" else DATA
        with np.load(path / d / "test.npz") as ds:
            m = ds["mask"]
            features = [ds[f"x{i}"] for i in range(m.shape[1])]
            y = ds["y"]
        for s in SEEDS:
            pred = predict(ROOT / "weights" / f"{d}-repair-{s}.pt", features, m, DEV)
            assert all(np.isfinite(a).all() for a in pred.values())
            assert np.allclose(pred["w"].sum(1), 1) and (pred["w"][m == 0] == 0).all()
            assert np.allclose(
                pred["score"], np.clip(pred["base"] - pred["O"], -1, 1), atol=1e-6
            )
            diff = abs(100 * np.mean(pred["label"] == y) - float(clean[d, s]["acc"]))
            assert diff < 1e-6, (d, s, diff)
            max_diff = max(max_diff, diff)
            ncheck += 1
    assert ncheck == 36
    import torch

    paired = 0
    for d in SETS:
        for seed in SEEDS:
            states = [
                torch.load(
                    ROOT / "weights" / f"{d}-{mode}-{seed}.pt",
                    map_location="cpu",
                    weights_only=True,
                )["state"]
                for mode in ("zero_target", "no_damage")
            ]
            first, second = states
            assert not first["read.weight"][1].count_nonzero()
            assert first["entropy_weight"].item() == first["read.bias"][1].item() == 0.0
            assert all(torch.equal(first[k], second[k]) for k in first)
            paired += 1
    out = dict(
        identical_zero_and_removed=paired,
        rows=len(all_rows),
        raw_test_checkpoints=ncheck,
        max_acc_error_pp=max_diff,
        max_summary_error=delta,
    )
    (ROOT / "export_check.json").write_text(json.dumps(out, indent=2))
    print(out)


if __name__ == "__main__":
    verify()
