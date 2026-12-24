"""Check training provenance, replay both splits, and measure intervention effects.
The training targets used below are recomputed only after class predictions.
"""

import csv, json, runpy, sys
from pathlib import Path
import numpy as np
import torch as t

ROOT = Path(__file__).resolve().parent
LITERAL = "--literal" in sys.argv
if LITERAL:
    sys.path.insert(0, str(ROOT / "literal"))
import experiment as ex
from model import MODES, dual, norm, targets, log
from experiment import SEEDS, SETS, DEV, CONDITIONS, digest, scores

KEYS = ("acc", "f1", "ece", "nll", "brier", "aurc")


def flat(s, n):
    return {
        k: (
            100 * round(s[k] * n) / n
            if k == "acc"
            else s[k] * (100 if k in ("f1", "ece", "aurc") else 1)
        )
        for k in KEYS
    }


def save(file, rows):
    with (ex.ROOT / file).open("w", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def independent(p, y):
    # Compute confidence bins with the same float32 boundary convention.
    prob = p.detach().cpu().numpy()
    lab = y.cpu().numpy()
    conf = prob.max(1)
    hit = prob.argmax(1) == lab
    n, k = prob.shape
    assert prob.min() >= 0 and np.max(np.abs(prob.sum(1) - 1)) < 1.0e-5
    order = np.argsort(-conf, kind="stable")
    cm = np.bincount(lab * k + prob.argmax(1), minlength=k * k).reshape(k, k)
    return dict(
        acc=hit.mean(),
        f1=(2 * cm.diagonal() / np.maximum(cm.sum(0) + cm.sum(1), 1)).mean(),
        ece=np.abs(
            np.bincount(
                np.minimum((10 * conf).astype(int), 9), weights=conf.astype(float) - hit
            )
        ).sum()
        / n,
        aurc=np.mean(np.cumsum(~hit[order]) / np.arange(1, n + 1)),
        nll=-np.log(np.maximum(prob[np.arange(n), lab].astype(float), 1.0e-8)).mean(),
        brier=np.square(prob - np.eye(k)[lab]).sum(1).mean(),
    )


class Probe:
    def __init__(self, net, ds, d, seed, m, split, diag, switches):
        self.net = net.eval()
        self.x, self.mask, self.y = ds
        self.mode = m
        self.seed = seed
        self.j = 0
        self.meta = dict(dataset=d, seed=seed, mode=m, split=split)
        self.diag = diag
        self.switches = switches
        self.error = 0
        self.verify = {}
        if not LITERAL:
            t.manual_seed(seed + 10000)
            for v in self.x:
                t.randn_like(v)
            self.one = t.zeros_like(self.mask).scatter_(
                1, t.multinomial(self.mask, 1), 1
            ) * (self.mask.sum(1, True) > 1)
            _, _, self.l0, self.p0, self.h0 = self.net.encode(self.x)

    def eval(self):
        self.net.eval()
        return self

    @t.no_grad()
    def __call__(self, x, m):
        c = CONDITIONS[self.j]
        self.j += 1
        out, _, a = self.net(x, m)
        self.verify[c] = independent(out, self.y)
        if LITERAL:
            return out, None, a
        if c == "missing":
            assert t.equal(m, self.mask - self.one)
        _, _, l, p, h = self.net.encode(x)
        if self.mode == "repair":
            no_o = a["base"].masked_fill(m == 0, -t.inf).softmax(1)
            for tag, w in [
                ("equal", norm(m)),
                ("base_only", (norm(m) + no_o) / 2),
                ("no_residual", a["q"]),
            ]:
                altered = dual(p, l, w)
                self.switches.append(
                    dict(
                        **self.meta,
                        condition=c,
                        switch=tag,
                        n=len(out),
                        changed=int((altered.argmax(1) != out.argmax(1)).sum()),
                        **flat(scores(altered, self.y), len(out)),
                    )
                )
        if c in ("clean", "noise90", "all90", "cross"):
            teacher = targets(p, l, self.p0, self.l0, m, self.y)
            eligible = teacher["eligible"].bool()
            valid_sample = eligible.any(1)
            mask = (
                (self.one.bool() & eligible) if c in ("noise90", "cross") else eligible
            )
            assert mask.any()

            def mse(pred, gt):
                return (pred[mask] - gt[mask]).square().mean().item()

            def top(a):
                tie = (a == a.masked_fill(~eligible, -t.inf).amax(1, True)) * eligible
                return ((tie * self.one).sum(1) / tie.sum(1).clamp_min(1))[
                    valid_sample
                ].mean().item() * 100

            b, g, o = teacher["b"], teacher["g"], teacher["O"]
            goal = g.masked_fill(~m.bool(), -t.inf).softmax(1)

            def align(q):
                return (goal * (log(goal) - log(q))).sum(1)[valid_sample].mean().item()

            r = dict(
                **self.meta,
                condition=c,
                n=int(mask.sum()),
                mse_B=mse(a["base"], b),
                zero_B=mse(t.zeros_like(b), b),
                mse_O=mse(a["O"], o),
                zero_O=mse(t.zeros_like(o), o),
                mse_A=mse(a["A"], self.h0),
                raw_A=mse(h, self.h0),
                mse_G=mse(a["score"], g),
                base_G=mse(a["base"], g),
                mean_abs_pred_O=a["O"][mask].abs().mean().item(),
                mean_abs_O=o[mask].abs().mean().item(),
                kl_q=align(a["q"]),
                kl_equal=align(norm(m)),
                eta=self.net.entropy_weight.item(),
                top_damage="",
                top_conflict="",
                top_entropy="",
                chance="",
            )
            if c in ("noise90", "cross"):
                r.update(
                    top_damage=top(a["O"]),
                    top_conflict=top(a["C"]),
                    top_entropy=top(h),
                    chance=(1 / m.sum(1))[valid_sample].mean().item() * 100,
                )
            self.diag.append(r)
        return out, None, a


def main():
    runpy.run_path(str(ex.ROOT / "audit.py"))
    rows = []
    diag = []
    switches = []
    manifest = []
    previous = {}
    if (ROOT / "previous" / "runs.csv").is_file():
        with (ROOT / "previous" / "runs.csv").open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                previous[
                    r["dataset"], int(r["seed"]), r["mode"], r["condition"], r["split"]
                ] = r
    sources = ex.sources()
    audit = dict(
        val_max=0,
        numpy_max=0,
        previous_max_pp=0,
        previous_max_unscaled=0,
        previous_rows=0,
    )
    for d in SETS:
        _, val, _ = ex.load(d)
        _, test, _ = ex.load(d, "test")
        for seed in SEEDS:
            for mode in ("repair",) if LITERAL else MODES:
                stem = f"{d}-{mode}-{seed}"
                path = ex.ROOT / "weights" / (stem + ".pt")
                record = json.loads(
                    (ex.ROOT / "validation" / (stem + ".json")).read_text()
                )
                net, obj = ex.restore(path)
                assert (
                    record["checkpoint"] == digest(path)
                    and obj["source"] == record["source"] == sources
                )
                assert (
                    obj["dataset"],
                    obj["seed"],
                    obj["mode"],
                    obj["beta"],
                    obj["gamma"],
                ) == (d, seed, mode, 1.0, 1.0)
                assert len(obj["train_loss"]) == 40 and obj["classifier_epochs"] == 35
                params = sum(x.numel() for x in net.parameters())
                assert record["params"] == params
                model = "literal" if LITERAL else mode
                manifest.append(
                    dict(
                        dataset=d,
                        seed=seed,
                        mode=model,
                        params=params,
                        sha256=record["checkpoint"],
                    )
                )
                for split, ds in [("val", val), ("test", test)]:
                    probe = Probe(net, ds, d, seed, model, split, diag, switches)
                    measured = ex.evaluate(probe, ds, seed)
                    for c in CONDITIONS:
                        n = len(ds[2])
                        rr = dict(
                            dataset=d,
                            seed=seed,
                            mode=model,
                            condition=c,
                            n=n,
                            split=split,
                            **flat(measured[c], n),
                            params=params,
                        )
                        rows.append(rr)
                        audit["numpy_max"] = max(
                            audit["numpy_max"],
                            *(abs(probe.verify[c][k] - measured[c][k]) for k in KEYS),
                        )
                        if split == "val":
                            audit["val_max"] = max(
                                audit["val_max"],
                                *(
                                    abs(record["validation"][c][k] - measured[c][k])
                                    for k in KEYS
                                ),
                            )
                        if (d, seed, model, c, split) in previous:
                            old = previous[d, seed, model, c, split]
                            audit["previous_rows"] += 1
                            for key in ("acc", "f1", "ece", "brier", "nll"):
                                item = (
                                    "previous_max_pp"
                                    if key in ("acc", "f1", "ece")
                                    else "previous_max_unscaled"
                                )
                                audit[item] = max(
                                    audit[item], abs(rr[key] - float(old[key]))
                                )
        print("Scored", d, len(rows), audit, flush=True)
    assert audit["numpy_max"] < 1.0e-5 and audit["val_max"] < 1.0e-5
    audit.update(
        models=len(manifest),
        rows=len(rows),
        params=np.mean([r["params"] for r in manifest]),
        torch=str(t.__version__),
        device=t.cuda.get_device_name() if DEV == "cuda" else DEV,
    )
    save("scores.csv", rows)
    save("manifest.csv", manifest)
    if not LITERAL:
        save("diagnostics.csv", diag)
        save("interventions.csv", switches)
    (ex.ROOT / "verification.json").write_text(json.dumps(audit, indent=2))
    print(audit)


if __name__ == "__main__":
    main()
