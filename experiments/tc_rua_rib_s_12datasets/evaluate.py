"""Apply exactly the same inputs to all methods for each dataset/split/seed."""
import csv
import os

import numpy as np
import torch as t

from train import ROOT, case, features, model, parse, sha, signature, verify

CONDITIONS = ("clean", "noise20", "noise50", "noise90", "all90", "missing", "occlude", "cross")


def scores(a, y):
    n, k = a.shape
    if not (np.isfinite(a).all() and a.min() >= 0 and np.abs(a.sum(1)-1).max() < 1e-4):
        raise ValueError("Invalid prediction probabilities")
    c = a.max(1)
    pred = a.argmax(1)
    hit = pred == y
    order = np.argsort(-c, kind="stable")
    cm = np.bincount(y*k+pred, minlength=k*k).reshape(k, k)
    bins = np.minimum((10*c).astype(int), 9)
    return dict(acc=100*hit.mean(),
                f1=100*np.mean(2*cm.diagonal()/np.maximum(1, cm.sum(1)+cm.sum(0))),
                ece=100*np.abs(np.bincount(bins, weights=c.astype(float)-hit)).sum()/n,
                nll=-np.log(a[np.arange(n), y].astype(float).clip(1e-8)).mean(),
                brier=np.square(a-np.eye(k)[y]).sum(1).mean(),
                aurc=100*np.mean(np.cumsum(~hit[order])/np.arange(1, n+1)))


def save(path, rows):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def metadata(root):
    seen, rows, labels, k = set(), [], {}, None
    for split in ("train", "val", "test"):
        path = root / (split + ".npz")
        with np.load(path, allow_pickle=False) as data:
            ids, y = data["ids"], data["y"]
            if not np.issubdtype(y.dtype, np.integer) or y.shape != ids.shape or y.ndim != 1:
                raise ValueError("Invalid IDs or labels")
            unique = set(ids.tolist())
            if len(unique) != len(ids) or seen.intersection(unique):
                raise ValueError(f"ID collision: {root.name} {split}")
            seen.update(unique)
            if k is None:
                k = len(np.unique(y))
            if not np.array_equal(np.unique(y), np.arange(k)):
                raise ValueError("Inconsistent classes")
            labels[split] = y.astype(np.int64)
            dims = [data[f"x{i}"].shape[1] for i in range(data["mask"].shape[1])]
            rows.append(dict(dataset=root.name, split=split, n=len(y), classes=k,
                             dims="/".join(map(str, dims)), min_class=np.bincount(y).min(),
                             missing=int((data["mask"] == 0).sum()), sha256=sha(path)))
    return rows, labels


def inputs(x, m, y, seed):
    t.manual_seed(seed + 10000)
    eps = [t.randn_like(v) for v in x]
    idx = t.multinomial(m, 1)
    one = t.zeros_like(m).scatter_(1, idx, 1) * (m.sum(1, True) > 1)
    for cond in CONDITIONS:
        mask = m - one if cond == "missing" else m
        if cond == "cross":
            # Labels only control the stress test. Never pass them to the network.
            xx = []
            selected, valid = one.cpu().numpy(), m.cpu().numpy()
            for j, v in enumerate(x):
                ix = t.arange(len(y), device=m.device)
                for c in np.unique(y):
                    rows = np.flatnonzero((y == c) & (selected[:, j] > 0))
                    if len(rows):
                        pool = np.flatnonzero((y != c) & (valid[:, j] > 0))
                        draw = t.randint(len(pool), (len(rows),), device=m.device)
                        ix[t.as_tensor(rows, device=m.device)] = t.as_tensor(pool, device=m.device)[draw]
                xx.append(v[ix])
        elif cond == "occlude":
            xx = [v * (1 - one[:, j, None] * (eps[j] > 0)) for j, v in enumerate(x)]
        elif cond == "clean":
            xx = x
        else:
            scale = dict(noise20=.2, noise50=.5, noise90=.9, all90=.9, missing=0.)[cond]
            noise = (m if cond == "all90" else one) * scale
            xx = [(v + e * noise[:, i, None]) * mask[:, i, None]
                  for i, (v, e) in enumerate(zip(x, eps))]
        yield cond, xx, mask


@t.no_grad()
def evaluate(args):
    rows, manifests, files = [], [], []
    for name in args.datasets:
        root = args.data / name
        parts, labels = metadata(root)
        files.extend(parts)
        ref_stats = None
        for seed in args.seeds:
            nets = {}
            params = {}
            for mode in args.modes:
                path = args.out / (case(name, mode, seed) + ".pt")
                ck = t.load(path, map_location="cpu", weights_only=True)
                verify(ck, signature(name, mode, seed, parts[0]["sha256"]))
                if ref_stats is None:
                    ref_stats = ck["stats"]
                if len(ref_stats) != len(ck["stats"]) or any(
                        not t.equal(a, b) for s, r in zip(ref_stats, ck["stats"]) for a, b in zip(s, r)):
                    raise ValueError("Inconsistent feature statistics")
                net = model(ck["dims"], ck["classes"], mode, args.device)
                net.load_state_dict(ck["state"], strict=True)
                nets[mode] = net.eval()
                params[mode] = ck["params"]
                meta = {k: v for k, v in ck.items() if k not in ("stats", "state", "dims")}
                manifests.append(dict(**meta, checkpoint=path.name, sha256=sha(path)))
            for split in ("val", "test"):
                y = labels[split]
                x, m, _, _ = features(root / (split + ".npz"), args.device, ref_stats)
                if len(y) != len(m):
                    raise ValueError("Misaligned labels")
                for cond, xx, mask in inputs(x, m, y, seed):
                    for mode, net in nets.items():
                        p, _, _ = net(xx, mask)
                        metric = scores(p.cpu().numpy(), y)
                        rows.append(dict(dataset=name, seed=seed, mode=mode, split=split,
                                         condition=cond, n=len(y), params=params[mode], **metric))
                del xx, x, mask, m
            print(f"Scored {name} seed {seed} ({len(rows)} rows)", flush=True)
    save(args.out / "manifest.csv", manifests)
    save(args.out / "splits.csv", files)
    save(args.out / "scores.csv", rows)
    print(f"Verified {len(manifests)} checkpoints, {len(rows)} evaluations in {args.out}", flush=True)


if __name__ == "__main__":
    evaluate(parse())
