"""Balanced, paired aggregation. Native Python, no torch needed for tables."""

from statistics import mean, stdev
from itertools import product
from pathlib import Path
import csv, json, math

ROOT = Path(__file__).resolve().parent
SETS = dict(
    ch_sims="CH-SIMS",
    cmu_mosi="CMU-MOSI",
    mintrec="MIntRec",
    meld_small="MELD-small",
    iemocap="IEMOCAP",
    uci_har="UCI HAR",
)
CONDS = dict(
    clean="原始",
    noise20="单路 0.2",
    noise50="单路 0.5",
    noise90="单路 0.9",
    all90="全路 0.9",
    missing="缺失一路",
    occlude="随机遮挡",
    cross="异类换配",
)
NAMES = dict(
    repair="改进版 B 先验",
    H33="H33",
    v2="原版 v2",
    tmc="TMC",
    pdf="PDF",
    corim="CoRiM",
    g_prior="改用 G 先验",
    fixed="改用零先验",
    current="G 先验、零损害目标",
    zero_target="B 先验、零损害目标",
    no_damage="去损害预测与扣减",
    no_rua="去 RUA",
    no_orth="去正交投影",
    literal="公式加 ε",
)
EXTERNAL = ("repair", "H33", "v2", "tmc", "pdf", "corim")
INTERNAL = (
    "repair",
    "g_prior",
    "fixed",
    "zero_target",
    "current",
    "no_damage",
    "no_rua",
    "no_orth",
    "literal",
)
FRESH = ("repair", "H33", "g_prior", "fixed")
GROUPS = {"main": (range(42, 48), tuple(NAMES)), "fresh": (range(48, 51), FRESH)}
KEYS = ("acc", "f1", "ece", "nll", "brier", "aurc")
S = {}
P = {}
M = {}
I = {}
X = {}


def read(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (ROOT / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def paired(values):
    assert len(values) == 6
    obs = abs(sum(values))
    flips = sum(
        abs(sum(a * b for a, b in zip(values, sign))) >= obs - 1.0e-10
        for sign in product([-1, 1], repeat=6)
    )
    return dict(
        delta=mean(values),
        p_two_sided=flips / 64,
        lo_leave1=min((sum(values) - v) / 5 for v in values),
        hi_leave1=max((sum(values) - v) / 5 for v in values),
    )


def aggregate():
    S.clear()
    P.clear()
    M.clear()
    I.clear()
    X.clear()
    raw = {}
    param = {}
    rawrows = []
    for part in (
        "scores.csv",
        "baseline/scores.csv",
        "literal/scores.csv",
        "fresh/scores.csv",
    ):
        for r in read(part):
            d, s, m, c, split = (
                r["dataset"],
                int(r["seed"]),
                r["mode"],
                r["condition"],
                r["split"],
            )
            group = "fresh" if part == "fresh/scores.csv" else "main"
            assert (
                m in GROUPS[group][1]
                and s in GROUPS[group][0]
                and c in CONDS
                and d in SETS
                and split in ("val", "test")
            )
            assert (split, d, m, s, c) not in raw
            a = {k: float(r[k]) for k in KEYS}
            assert all(math.isfinite(x) for x in a.values())
            assert 0 <= a["acc"] <= 100 and 0 <= a["aurc"] <= 100
            raw[split, d, m, s, c] = a
            assert param.setdefault((m, d), int(r["params"])) == int(r["params"])
            rawrows.append(
                dict(
                    group=group,
                    split=split,
                    dataset=d,
                    seed=s,
                    mode=m,
                    condition=c,
                    n=int(r["n"]),
                    params=int(r["params"]),
                    **a,
                )
            )
    assert len(rawrows) == sum(
        len(seeds) * len(modes) * 2 * 6 * 8 for seeds, modes in GROUPS.values()
    )
    save("trials.csv", rawrows)
    for group, (seeds, modes) in GROUPS.items():
        for split in ("val", "test"):
            for m, s in product(modes, seeds):
                for d, c in product([*SETS, "avg"], [*CONDS, "avg8"]):
                    if c == "avg8":
                        vals = [raw[split, d, m, s, cc] for cc in CONDS]
                    elif d == "avg":
                        vals = [raw[split, dd, m, s, c] for dd in SETS]
                    else:
                        continue
                    raw[split, d, m, s, c] = {k: mean(a[k] for a in vals) for k in KEYS}
            for d, c in product([*SETS, "avg"], [*CONDS, "avg8"]):
                for m in modes:
                    rows = [raw[split, d, m, s, c] for s in seeds]
                    record = dict(
                        group=group,
                        split=split,
                        dataset=d,
                        condition=c,
                        mode=m,
                        seeds=len(seeds),
                        params=(
                            mean(param[m, dd] for dd in SETS)
                            if d == "avg"
                            else param[m, d]
                        ),
                    )
                    for k in KEYS:
                        seq = [x[k] for x in rows]
                        record[k] = mean(seq)
                        record[k + "_sd"] = stdev(seq)
                    S[group, split, d, c, m] = record
                if d != "avg":
                    continue
                for m, k in product(modes[1:], KEYS):
                    diffs = {
                        ds: S[group, split, ds, c, "repair"][k]
                        - S[group, split, ds, c, m][k]
                        for ds in SETS
                    }
                    seq = [
                        raw[split, d, "repair", s, c][k] - raw[split, d, m, s, c][k]
                        for s in seeds
                    ]
                    sign = 1 if k in ("acc", "f1") else -1
                    wins = lambda seq: sum(v * sign > 1.0e-9 for v in seq)
                    P[group, split, c, m, k] = dict(
                        group=group,
                        split=split,
                        condition=c,
                        versus=m,
                        metric=k,
                        **paired(list(diffs.values())),
                        wins=wins(diffs.values()),
                        ties=sum(abs(v) <= 1.0e-9 for v in diffs.values()),
                        seeds_better=wins(seq),
                        sd_seed_delta=stdev(seq),
                        **diffs,
                    )
                if group == "main":
                    for key in KEYS:
                        # 2 x 2. For the interaction, values are B-G with real damage minus B-G with zero target.
                        for label, terms in {
                            "B_vs_G_realO": {"repair": 1, "g_prior": -1},
                            "B_vs_G_zeroO": {"zero_target": 1, "current": -1},
                            "realO_vs_zeroO_B": {"repair": 1, "zero_target": -1},
                            "realO_vs_zeroO_G": {"g_prior": 1, "current": -1},
                            "interaction": {
                                "repair": 1,
                                "g_prior": -1,
                                "zero_target": -1,
                                "current": 1,
                            },
                        }.items():
                            changes = {
                                ds: sum(
                                    S[group, split, ds, c, m][key] * v
                                    for m, v in terms.items()
                                )
                                for ds in SETS
                            }
                            X[split, c, key, label] = dict(
                                split=split,
                                condition=c,
                                metric=key,
                                contrast=label,
                                **paired(list(changes.values())),
                                **changes,
                            )
    save("summary.csv", list(S.values()))
    save("paired.csv", list(P.values()))
    save("factorial.csv", list(X.values()))
    ds = read("diagnostics.csv")
    assert len(ds) == 8 * 36 * 2 * 4
    for split, m, c in product(
        ("val", "test"), INTERNAL[:-1], ("clean", "noise90", "all90", "cross")
    ):
        rows = [
            x
            for x in ds
            if x["mode"] == m and x["split"] == split and x["condition"] == c
        ]
        assert len(rows) == 36
        rec = dict(split=split, mode=m, condition=c)
        for k in list(rows[0])[6:]:
            rec[k] = mean(float(x[k]) for x in rows) if rows[0][k] != "" else ""
        rec.update(
            O_improved=sum(float(x["mse_O"]) < float(x["zero_O"]) for x in rows),
            G_improved=sum(float(x["mse_G"]) < float(x["base_G"]) for x in rows),
        )
        M[split, m, c] = rec
    save("risk_summary.csv", list(M.values()))
    switches = read("interventions.csv")
    assert len(switches) == 36 * 2 * 8 * 3
    for split, c, tag in product(
        ("val", "test"), [*CONDS, "avg8"], ("equal", "base_only", "no_residual")
    ):
        r = [
            v
            for v in switches
            if v["split"] == split
            and v["switch"] == tag
            and (v["condition"] == c or c == "avg8")
        ]
        I[split, c, tag] = dict(
            split=split,
            condition=c,
            switch=tag,
            n=sum(int(v["n"]) for v in r),
            changed=sum(int(v["changed"]) for v in r),
            **{k: mean(float(v[k]) for v in r) for k in KEYS},
        )
    save("switch_summary.csv", list(I.values()))


if __name__ == "__main__":
    aggregate()
    for group, (_, modes) in GROUPS.items():
        print(group)
        for m in modes:
            print(
                m,
                *[
                    f"{S[group,'test','avg',c,m][k]:.5f}"
                    for c in ("clean", "avg8")
                    for k in ("acc", "f1", "ece", "aurc")
                ],
            )
    print(M["test", "repair", "noise90"])
