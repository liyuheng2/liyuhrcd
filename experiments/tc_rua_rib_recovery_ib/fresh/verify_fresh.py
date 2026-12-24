"""Replay fresh weights, recompute all metrics with NumPy, verify score table."""

import csv
import json
import sys
from run import HERE, PARENT, factory, modes, seeds, ex
from measure import independent


def key(d, s, m, part, c):
    return (d, int(s), m, part, c)


def main():
    with (HERE / "scores.csv").open(encoding="utf-8-sig") as f:
        lookup = {
            key(r["dataset"], r["seed"], r["mode"], r["split"], r["condition"]): r
            for r in csv.DictReader(f)
        }
    assert len(lookup) == 1152
    keys = ("acc", "f1", "ece", "nll", "brier", "aurc")
    maxima = {k: 0 for k in keys}
    deviations = maxima.copy()
    n = 0
    score = ex.scores

    def checked(p, y):
        got, ref = score(p, y), independent(p, y)
        for k in keys:
            deviations[k] = max(deviations[k], float(abs(got[k] - ref[k])))
        return got

    ex.scores = checked
    ex.Model = factory
    for d in ex.SETS:
        dat = {p: ex.load(d, p)[1] for p in ("val", "test")}
        for m in modes:
            for s in seeds:
                stem = f"{d}-{m}-{s}"
                path = HERE / "weights" / (stem + ".pt")
                rec = json.loads((HERE / "results" / (stem + ".json")).read_text())
                assert rec["checkpoint"] == ex.digest(path)
                net, obj = ex.restore(path)
                assert rec["source"] == obj["source"]
                for f, digest in rec["source"].items():
                    assert ex.digest(PARENT / f) == digest
                for part, inputs in dat.items():
                    size = len(inputs[2])
                    for c, r in ex.evaluate(net, inputs, s).items():
                        row = lookup.pop(key(d, s, m, part, c))
                        assert int(row["n"]) == size and rec["params"] == int(
                            row["params"]
                        )
                        for k in keys:
                            v = r[k]
                            x = (
                                100 * round(v * size) / size
                                if k == "acc"
                                else v * 100 if k in ("f1", "ece", "aurc") else v
                            )
                            maxima[k] = max(maxima[k], abs(float(row[k]) - x))
                        n += 1
    assert not lookup and n == 1152
    assert max(maxima.values()) < 1e-4 and max(deviations.values()) < 1e-5
    report = dict(
        checked_rows=n,
        models=n // 16,
        max_delta_vs_csv=maxima,
        numpy_max_delta_unscaled=deviations,
    )
    print(report)
    (HERE / "verification.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()
