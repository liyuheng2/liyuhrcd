"""Post hoc paired inference intervention. The trained backbone stays fixed."""
import csv
from statistics import fmean

import torch as t

from evaluate import CONDITIONS, inputs, metadata, save
from train import case, features, model, parse, signature, verify
from model import dual


@t.no_grad()
def diagnose(args):
    with (args.out / "scores.csv").open(encoding="utf-8-sig") as f:
        baseline = {(r["dataset"], int(r["seed"]), r["condition"]): float(r["acc"])
                    for r in csv.DictReader(f) if r["split"] == "test" and r["mode"] == "full"}
    results = []
    for name in args.datasets:
        root = args.data / name
        parts, labels = metadata(root)
        y = t.as_tensor(labels["test"], device=args.device)
        for seed in args.seeds:
            path = args.out / (case(name, "full", seed) + ".pt")
            ck = t.load(path, map_location="cpu", weights_only=True)
            verify(ck, signature(name, "full", seed, parts[0]["sha256"]))
            net = model(ck["dims"], ck["classes"], "full", args.device)
            net.load_state_dict(ck["state"])
            net.eval()
            x, m, _, _ = features(root / "test.npz", args.device, ck["stats"])
            for cond, xx, mask in inputs(x, m, labels["test"], seed):
                pred, _, aux = net(xx, mask)
                w = aux["w"]
                if cond == "clean":
                    original = w
                eq = mask / mask.sum(1, keepdim=True)
                _, _, logits, p = net.encode(xx)
                pooled = dual(p, logits, eq)
                hit = pred.argmax(1) == y
                fixed = pooled.argmax(1) == y
                acc = 100 * hit.double().mean().item()
                if abs(acc - baseline[name, seed, cond]) > 1e-8:
                    raise ValueError(f"Mismatch in replay, {name} {seed} {cond}")
                # TV is the total probability mass moved away from equal weights.
                tv = (w - eq).abs().sum(1).double().mean().item() / 2
                flips = (pred.argmax(1) != pooled.argmax(1)).double().mean().item()
                win = (hit & ~fixed).double().mean().item()
                loss = (fixed & ~hit).double().mean().item()
                delta = None
                count = 0
                if cond in ("noise20", "noise50", "noise90", "occlude", "cross"):
                    changed = t.stack([a.ne(b).any(1) for a, b in zip(x, xx)], dim=1)
                    if (changed.sum(1) > 1).any():
                        raise ValueError("Single-view intervention required")
                    count = changed.sum().item()
                    if count:
                        delta = 100 * (w - original)[changed].double().mean().item()
                results.append(dict(dataset=name, seed=seed, condition=cond, n=len(y), tv=100*tv,
                                    changed_class=100*flips, acc=acc, forced_equal_acc=100*fixed.double().mean().item(),
                                    gain=100*(win-loss), corrected=100*win, spoiled=100*loss,
                                    altered_views=count, altered_weight_delta=delta))
    save(args.out / "fusion_audit.csv", results)
    keys = ("tv", "changed_class", "acc", "forced_equal_acc", "gain", "corrected", "spoiled")
    print("Test, paired inference intervention (percentage points)")
    for c in (*CONDITIONS, "avg8"):
        group = [r for r in results if r["condition"] == c or c == "avg8"]
        print(c, " ".join(f"{k}={fmean(r[k] for r in group):.4f}" for k in keys))
    print(f"Replayed and verified {len(results)} test cells.")


if __name__ == "__main__":
    diagnose(parse())
