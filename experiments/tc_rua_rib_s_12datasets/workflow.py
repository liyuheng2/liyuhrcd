"""Reproduce the fixed 12-dataset comparison in PyCharm or at a terminal."""
import csv
import subprocess
import sys
from statistics import mean

import torch

from train import ROOT, DATASETS, SEEDS, MODES, train, parse
from evaluate import evaluate
from diagnose import diagnose


def preview(out):
    with (out / "scores.csv").open(encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "test"]
    print("Test accuracy (%)                  Clean                 7 corruptions")
    print("dataset              Full    TMC    PDF  CoRiM    Full    TMC    PDF  CoRiM")
    for name in DATASETS:
        data = [r for r in rows if r["dataset"] == name]
        values = [mean(float(r["acc"]) for r in data
                       if r["mode"] == mode and (r["condition"] == "clean") == clean)
                  for clean in (True, False) for mode in MODES[:4]]
        print(f"{name:17}" + "".join(f"{v:7.2f}" for v in values))


if __name__ == "__main__":
    args = parse()
    if (set(args.datasets) != set(DATASETS) or set(args.seeds) != set(SEEDS)
            or set(args.modes) != set(MODES)):
        raise SystemExit("For subsets use train.py and evaluate.py with a separate --out")
    if args.device.startswith("cuda"):
        print(torch.cuda.get_device_name(torch.device(args.device)))
    print("TC-RUA-RIB-S, beta=gamma=1, seeds 42/43/44, 12 datasets, 15 configurations")
    train(args)
    evaluate(args)
    preview(args.out)
    diagnose(args)
    report = ROOT / "report.py"
    subprocess.run([sys.executable, str(report), "--out", str(args.out)], check=True)
