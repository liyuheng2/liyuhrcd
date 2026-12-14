"""Rebuild the v3.1 comparison from saved test metrics without training."""

import csv
import json
import math
from itertools import product
from statistics import mean, stdev

from run import SETS, SEEDS, CONDITIONS, ROOT
from model import MODES

REF = ("uniform", "v2", "v3")
METHODS = REF + tuple(MODES)
LABEL = {"rib": "v3.1", "uniform": "均匀融合"}
KEYS = ("dataset", "method", "seed", "condition")
MULTI = ("utility_kl", "uniform_kl", "gate")
BASELINES = "uniform entropy pdf logit early corim prob gate dbf gbaf tmc".split()


def omit_empty_diagnostics(records):
    """In earlier logs a zero denominator produced placeholder zeros."""
    for (dataset, _, _, condition), metrics in records.items():
        if condition == "missing" and dataset in ("meld_small", "uci_har"):
            for field in MULTI:
                metrics.pop(field, None)


def save(name, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (ROOT / name).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def references():
    ref = ROOT / "reference.csv"
    if not ref.exists():
        return {}
    records = {}
    with ref.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = row["dataset"], row["method"], int(row["seed"]), row["condition"]
            if key in records:
                raise ValueError(f"Repeated reference row: {key}")
            records[key] = {k: float(v) for k, v in row.items() if k not in KEYS and v}
    if set(records) != set(product(SETS, REF, SEEDS, CONDITIONS)):
        raise ValueError(f"Missing or unexpected reference rows in {ref}")
    return records


def aggregate(records, methods=METHODS):
    result = {}
    for dataset, method, condition in product([*SETS, "mean"], methods, CONDITIONS):
        group = SETS if dataset == "mean" else [dataset]
        row = dict(dataset=dataset, method=method, condition=condition)
        runs = [records[d, method, s, condition] for d, s in product(group, SEEDS)]
        if not all(r.keys() - set(MULTI) == runs[0].keys() - set(MULTI) for r in runs):
            raise ValueError(f"Inconsistent fields: {method} {condition}")
        for key in dict.fromkeys(k for record in runs for k in record):
            # Average within each seed before computing the across-seed SD.
            eligible = [
                d
                for d in group
                if all(key in records[d, method, s, condition] for s in SEEDS)
            ]
            if not eligible:
                continue
            scores = [
                mean(records[d, method, s, condition][key] for d in eligible)
                for s in SEEDS
            ]
            row[key], row[key + "_sd"] = mean(scores), stdev(scores)
        result[dataset, method, condition] = row
    return result


def table(header, rows):
    def line(fields):
        return "| " + " | ".join(fields) + " |"

    return "\n".join(
        [line(header), line(["---"] + ["---:"] * (len(header) - 1)), *map(line, rows)]
    )


def pct(value):
    return f"{100*value:.2f}"


def baseline_tables(data):
    """Cross-check the existing v2 benchmark before joining the new runs."""
    old = {}
    with (ROOT / "baselines.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = row["dataset"], row["method"], row["condition"]
            if key in old:
                raise ValueError(f"Duplicate entry {key}")
            old[key] = {k: float(row[k]) for k in ("acc", "f1", "ece")}
            if not all(0 <= v <= 1 for v in old[key].values()):
                raise ValueError(f"Invalid entry {key}")
    if set(old) != set(product(SETS, BASELINES, CONDITIONS)):
        raise ValueError("Unexpected baseline coverage")
    for ds, c in product(SETS, CONDITIONS):
        key = ds, "uniform", c
        if any(abs(data[key][k] - v) > 1e-7 for k, v in old[key].items()):
            raise ValueError(f"Different uniform benchmark at {key}")
    methods = ["rib", "v2", "v3", *BASELINES]

    def metric(ds, method, condition="clean", field="acc"):
        source = old if method in BASELINES else data
        return source[ds, method, condition][field]

    def overall(method, condition="clean", field="acc"):
        return mean(metric(d, method, condition, field) for d in SETS)

    return [
        "## 与既有 11 个基线的逐数据集比较",
        "下表为干净测试 ACC（%）。同一批特征、划分与三个种子。11 个基线沿用 v2 实验的实测均值，来自本地特征级适配，未使用论文中的原始分数。均匀融合的各条件 ACC、Macro-F1、ECE 已与历史记录逐项复核。",
        table(
            [
                "方法",
                "CH-SIMS",
                "CMU-MOSI",
                "MIntRec",
                "MELD-small",
                "IEMOCAP",
                "UCI-HAR",
                "平均 ACC",
                "平均 F1",
                "平均 ECE",
            ],
            [
                [LABEL.get(m, m)]
                + [pct(metric(d, m)) for d in SETS]
                + [pct(overall(m, field=k)) for k in ("acc", "f1", "ece")]
                for m in methods
            ],
        ),
        "下表为各条件的平均 ACC（%）。每项先在数据集内平均三个种子，再对六个数据集等权平均。",
        table(
            ["方法", *CONDITIONS],
            [
                [LABEL.get(m, m)] + [pct(overall(m, c)) for c in CONDITIONS]
                for m in methods
            ],
        ),
    ]


def render(data):
    refs = REF if ("mean", "v2", "clean") in data else ()

    def get(method="rib", cond="clean", d="mean"):
        return data[d, method, cond]

    def val(row, k):
        return pct(row[k]) + " ± " + pct(row[k + "_sd"])

    def risk(row, keys):
        return [f"{row[k]:.4f}" for k in keys.split()]

    lines = [
        "# TC-RUA-RIB v3.1 实验报告",
        f"本轮覆盖 {len(SETS)} 个数据集、{len(SEEDS)} 个随机种子和 {len(CONDITIONS)} 种条件。"
        f"完整模型及 {len(MODES)-1} 个消融共 {len(SETS)*len(SEEDS)*len(MODES)} 组训练。"
        + (
            "均匀融合、v2、v3 来自上轮记录。"
            if refs
            else "本次只报告当前运行的模型，未加载历史对照。"
        )
        + "此前的测试结果已用于设计新版，以下比较仅供探索，独立泛化需另行验证。",
        "ACC、Macro-F1 和 ECE 以百分数表示，ECE、NLL、Brier 和 MAE 越低越好。"
        "每个种子先对数据集等权平均，再计算种子间均值和样本标准差（±）。"
        "差值按原始值计算。CSV 中 rib 指 v3.1，百分数指标存为 0 到 1 的比例。",
        "## 干净测试集上的分类与校准",
        table(
            ["模型", "ACC", "Macro-F1", "ECE", "NLL", "Brier"],
            [
                [LABEL.get(m, m)]
                + [val(get(m), k) for k in ("acc", "f1", "ece")]
                + risk(get(m), "nll brier")
                for m in (*refs, "rib")
            ],
        ),
        table(
            [
                "数据集",
                *(["均匀 ACC", "v2 ACC", "v3 ACC"] if refs else []),
                "v3.1 ACC",
                *(["Δ v2（百分点）"] if refs else []),
                "v3.1 F1",
                "v3.1 ECE",
            ],
            [
                [d]
                + [pct(get(m, d=d)["acc"]) for m in refs]
                + [
                    val(get(d=d), "acc"),
                    *(
                        [
                            (
                                f"{100*(get(d=d)['acc']-get('v2',d=d)['acc']):+.3f}"
                                if abs(get(d=d)["acc"] - get("v2", d=d)["acc"])
                                >= 0.000005
                                else "0.000"
                            )
                        ]
                        if refs
                        else []
                    ),
                    pct(get(d=d)["f1"]),
                    pct(get(d=d)["ece"]),
                ]
                for d in SETS
            ],
        ),
        "## 鲁棒性与同模型推理干预",
        "表内均为 ACC（%）。最后两列保留 v3.1 的模型参数，只把融合方式换为均匀加权或直接使用预测效用分布。"
        "cross 用异类样本替换一路，测试标签仅用于选取供体和离线评估。",
        table(
            [
                "条件",
                *[LABEL.get(m, m) for m in refs],
                "v3.1",
                "同模型等权",
                "直接效用",
            ],
            [
                [c]
                + [pct(get(m, c)["acc"]) for m in refs]
                + [val(get(cond=c), "acc")]
                + [pct(get(cond=c)[k]) for k in ("switch_acc", "direct_acc")]
                for c in CONDITIONS
            ],
        ),
        "## 消融与版本对照",
        "前三项为干净测试，后三项 MAE 为单路 0.9 噪声下的污染强度、熵变化与干净参考冲突误差。"
        "后两项的监督目标随模型主干变化。",
        table(
            [
                "模型",
                "ACC",
                "F1",
                "ECE",
                "单路 0.9 ACC",
                "缺一路 ACC",
                "换配 ACC",
                "O MAE",
                "A MAE",
                "C MAE",
            ],
            [
                [
                    LABEL.get(m, m),
                    val(get(m), "acc"),
                    pct(get(m)["f1"]),
                    pct(get(m)["ece"]),
                ]
                + [pct(get(m, c)["acc"]) for c in ("noise90", "missing", "cross")]
                + risk(get(m, "noise90"), "mae_o mae_a mae_c")
                for m in (*refs[1:], *MODES)
            ],
        ),
        "## v3.1 风险预测与简单参照",
        "单路 0.9 噪声下比较 MAE。O 的参照是训练强度均值 0.4 与能量估计，A 的参照是零熵变化，C 的参照是当前冲突与恒零。"
        "O 和 A 统计全部有效视图，含未加噪的视图，C 统计全部有效模态对。排序率按加噪视图与同一样本其他有效视图的配对计算，平局计半分。",
        table(
            [
                "数据集",
                "O",
                "O 常数",
                "O 能量",
                "A",
                "A 零变化",
                "C",
                "C 当前",
                "C 恒零",
                "排序率（%）",
            ],
            [
                [d]
                + risk(
                    get(cond="noise90", d=d),
                    "mae_o const_o energy_mae mae_a const_a mae_c current_c const_c",
                )
                + [pct(get(cond="noise90", d=d)["ordering"])]
                for d in [*SETS, "mean"]
            ],
        ),
        "## 干净 ACC 的数据集配对比较",
        f"每个数据集先对种子求均值，然后对 {len(SETS)} 个差值穷举 {2**len(SETS)} 种符号翻转。"
        "差值为 v3.1 减去对照。双侧 p 值未经多重比较校正，结果不显著也不能证明等效。",
    ]
    paired = []
    for m in (*refs, *MODES):
        if m == "rib":
            continue
        ds = [get(d=d)["acc"] - get(m, d=d)["acc"] for d in SETS]
        ds = [0.0 if abs(a) <= 1e-7 else a for a in ds]
        p = mean(
            int(abs(sum(a * b for a, b in zip(ds, signs))) >= abs(sum(ds)) - 1e-12)
            for signs in product((-1, 1), repeat=len(ds))
        )
        paired.append(
            [
                LABEL.get(m, m),
                f"{mean(ds)*100:+.3f}",
                str(sum(a > 0 for a in ds)),
                str(ds.count(0)),
                str(sum(a < 0 for a in ds)),
                f"{p:.4f}",
            ]
        )
    lines.append(table(["对照", "Δ 百分点", "胜", "平", "负", "p"], paired))
    if refs and (ROOT / "baselines.csv").exists():
        lines.extend(baseline_tables(data))
    return "\n\n".join(lines) + "\n"


def compare():
    records = references()
    methods = METHODS if records else MODES
    for d, m, s in product(SETS, MODES, SEEDS):
        path = ROOT / "results" / f"{d}-{m}-{s}.json"
        metrics = json.loads(path.read_text(encoding="utf-8"))
        if set(metrics) != set(CONDITIONS):
            raise ValueError(f"Condition mismatch: {path}")
        for c in CONDITIONS:
            records[d, m, s, c] = metrics[c]
    for key, values in records.items():
        if not all(math.isfinite(v) for v in values.values()):
            raise ValueError(f"Non-finite metric: {key}")
        if not all(0 <= values[k] <= 1.000001 for k in ("acc", "f1", "ece")):
            raise ValueError(f"Invalid probability metric: {key}")
    omit_empty_diagnostics(records)
    data = aggregate(records, methods)
    markdown = render(data)
    save("runs.csv", [dict(zip(KEYS, k), **v) for k, v in records.items()])
    save("summary.csv", list(data.values()))
    (ROOT / "RESULTS.md").write_text(markdown, encoding="utf-8")
    print(f"{len(records)} evaluation rows. See RESULTS.md.")


if __name__ == "__main__":
    compare()
