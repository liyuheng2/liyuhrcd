"""Build complete metrics, matched comparisons and human-readable tables."""

import csv
import json
import itertools
import math
from statistics import mean, stdev
from run import ROOT, SETS, BASE, MODES, SEEDS, CONDITIONS, ABL

NAMES = dict(
    zip(SETS, ["CH-SIMS", "CMU-MOSI", "MIntRec", "MELD-small", "IEMOCAP", "UCI-HAR"])
)
METRICS = ["acc", "f1", "ece", "nll", "brier"]
EXTRA = ["mae_o", "rmse_o", "mae_a", "rmse_a", "mae_c", "rmse_c", "shift"]
MODES_ALL = MODES + ["switch"]
records = {}
for d, a, s in itertools.product(SETS, MODES, SEEDS):
    path = ROOT / "results" / f"{d}-{a}-{s}.json"
    values = json.loads(path.read_text())
    assert set(values) == set(CONDITIONS), path
    for c, b in values.items():
        assert all(math.isfinite(v) for v in b.values())
        assert all(0 <= b[k] <= 1.000001 for k in ("acc", "f1", "ece"))
        records[d, a, s, c] = {
            k: v for k, v in b.items() if not k.startswith("switch_")
        }
        if a == "full":
            records[d, "switch", s, c] = {k: b["switch_" + k] for k in METRICS}


def save(name, rows):
    with (ROOT / name).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for row in rows for k in row))
        )
        writer.writeheader()
        writer.writerows(rows)


save(
    "runs.csv",
    [
        dict(dataset=d, method=a, seed=s, condition=c, **v)
        for (d, a, s, c), v in records.items()
    ],
)
summary = []
data = {}
for d, a, c in itertools.product(SETS + ["mean"], MODES_ALL, CONDITIONS):
    row = dict(dataset=d, method=a, condition=c)
    for k in METRICS + EXTRA:
        keys = SETS if d == "mean" else [d]
        if not all(k in records[x, a, s, c] for x in keys for s in SEEDS):
            continue
        raw = [mean(records[x, a, s, c][k] for x in keys) for s in SEEDS]
        row[k] = mean(raw)
        row[k + "_sd"] = stdev(raw)
        data[d, a, c, k] = mean(raw)
    summary.append(row)
save("summary.csv", summary)


def paired(a, c, k):
    # Use datasets as the unit of analysis. Keep training seeds nested.
    diff = [data[d, "full", c, k] - data[d, a, c, k] for d in SETS]
    threshold = abs(sum(diff)) - 1e-12
    p = mean(
        int(abs(sum(x * y for x, y in zip(signs, diff))) >= threshold)
        for signs in itertools.product((-1, 1), repeat=len(diff))
    )
    return dict(
        method=a,
        condition=c,
        metric=k,
        delta=mean(diff),
        positive=sum(x > 1e-9 for x in diff),
        ties=sum(abs(x) <= 1e-9 for x in diff),
        negative=sum(x < -1e-9 for x in diff),
        p_two_sided=p,
        **dict(zip(SETS, diff)),
    )


tests = []
for c, k in itertools.product(CONDITIONS, METRICS):
    group = [paired(a, c, k) for a in MODES_ALL if a != "full"]
    prev = 0
    for i, row in enumerate(sorted(group, key=lambda r: r["p_two_sided"])):
        prev = max(prev, min(1, row["p_two_sided"] * (len(group) - i)))
        row["p_holm"] = prev
    tests.extend(group)
save("paired.csv", tests)


def value(a, c="clean", k="acc", d="mean"):
    return data[d, a, c, k]


def percent(v):
    return f"{v*100:.2f}"


def entry(a, c="clean", k="acc", d="mean"):
    return percent(value(a, c, k, d))


def delta(a, c="clean", k="acc", d="mean"):
    change = 100 * (value("full", c, k, d) - value(a, c, k, d))
    return f"{change:+.2f}" if abs(change) >= 0.005 else "0.00"


def table(header, rows):
    def line(r):
        return "| " + " | ".join(r) + " |"

    return "\n".join(
        [line(header), line(["---"] + ["---:"] * (len(header) - 1))]
        + [line(r) for r in rows]
    )


def best(c, k="acc", d="mean"):
    return max(BASE, key=lambda a: value(a, c, k, d))


b = best("clean")
f = best("clean", "f1")
report = [
    "# TC-RUA-RIB v2 六数据集验证",
    f'每套数据取三个种子的平均值，再对六套数据等权平均。完整模型在干净测试集上的 ACC 为 **{entry("full")}%**，Macro-F1 为 **{entry("full",k="f1")}%**。按 ACC 排名第一的外部或简单基线是 {b}（{entry(b)}%），按 Macro-F1 排名第一的基线是 {f}（{entry(f,k="f1")}%）。',
    f'完整模型相对独立重训的均匀融合，ACC 变化为 **{delta("uniform")} 个百分点**。将同一模型的推理权重切回均匀值后，ACC 为 {entry("switch")}% 。动态 IB 相对固定 IB 的差为 {delta("fixed")} 个百分点，相对错位证据的差为 {delta("shuffle_e")} 个百分点。',
    "## 各数据集的干净测试结果",
    "表内为 ACC（%）。末两列是在该数据集上按测试均值列出的最佳基线及其分数，仅作描述，不参与训练或参数选择。",
    table(
        ["数据集", "完整", "均匀", "PDF", "DBF", "CoRiM", "最高基线", "ACC"],
        [
            [NAMES[d]]
            + [entry(a, d=d) for a in ["full", "uniform", "pdf", "dbf", "corim"]]
            + [best("clean", d=d), entry(best("clean", d=d), d=d)]
            for d in SETS
        ],
    ),
    "## 基线与可靠性",
    "ACC、Macro-F1 和 ECE 使用百分数。± 为各个种子跨数据集均值的样本标准差。ECE、NLL、Brier 越低越好。论文方法均为特征级适配，具体设置见 [实验说明](README.md)。",
    table(
        ["方法", "ACC ± SD", "Macro-F1", "ECE", "NLL", "Brier"],
        [
            [
                a,
                entry(a)
                + " ± "
                + percent(
                    stdev(
                        mean(records[d, a, s, "clean"]["acc"] for d in SETS)
                        for s in SEEDS
                    )
                ),
                entry(a, k="f1"),
                entry(a, k="ece"),
                f'{value(a,k="nll"):.4f}',
                f'{value(a,k="brier"):.4f}',
            ]
            for a in sorted(["full"] + BASE, key=lambda a: -value(a))
        ],
    ),
    "## 鲁棒性",
    "每行是相同条件下的六数据集平均 ACC（%）。换配使用异类样本替换一个模态并保留原标签，属于人为冲突压力测试。",
    table(
        ["条件", "完整", "均匀", "早融合", "PDF", "DBF", "CoRiM", "最高基线", "ACC"],
        [
            [c]
            + [entry(a, c) for a in ["full", "uniform", "early", "pdf", "dbf", "corim"]]
            + [best(c), entry(best(c), c)]
            for c in CONDITIONS
        ],
    ),
    "## 消融与同模型干预",
    "差值为完整模型减去对照的 ACC，单位为百分点。正值代表完整模型更高。switch 只替换最终权重，其他行独立训练。",
    table(
        [
            "方法",
            "干净 ACC",
            "干净 F1",
            "干净 ECE",
            "Δ干净",
            "Δ强噪声¹",
            "Δ缺失",
            "Δ遮挡",
            "Δ换配",
        ],
        [
            [a, entry(a), entry(a, k="f1"), entry(a, k="ece")]
            + [delta(a, c) for c in ["clean", "noise90", "missing", "occlude", "cross"]]
            for a in ["full", "switch", "uniform"] + ABL
        ],
    ),
    "¹ 单个有效模态加入 0.9 标准差的噪声。",
    "## 风险估计",
    "下表使用单模态 0.9 噪声。每格为 MAE / RMSE。O 预测污染强度，A 预测熵的有符号变化，C 预测干净参考冲突。A、C 的参考值来自各自模型，所以它们随主干改变。最后一列是融合权重相对等权的平均 L1 距离。",
    table(
        ["方法", "O", "A", "C", "权重偏移"],
        [
            [a]
            + [
                " / ".join(
                    f'{value(a,"noise90",k+"_"+task):.4f}' for k in ["mae", "rmse"]
                )
                for task in "oac"
            ]
            + [f'{value(a,"noise90","shift"):.4f}']
            for a in [
                "full",
                "fixed",
                "shuffle_e",
                "no_ib",
                "isolated",
                "no_rua",
                "flat",
                "semantic",
            ]
        ],
    ),
    "## 配对差异与解释范围",
    "对每个数据集先平均三个种子。下表是干净 ACC，按六个数据集的差值穷举 64 种符号翻转，给出双侧探索性 p 值。Holm 校正覆盖同一指标、同一条件下全部 26 个对照。六项任务的数量限制了检验分辨率，不能用未达显著来证明等效。",
    table(
        ["对照", "Δ百分点", "胜 / 平 / 负", "p", "Holm p"],
        [
            [
                a,
                delta(a),
                f"{r['positive']} / {r['ties']} / {r['negative']}",
                f"{r['p_two_sided']:.4f}",
                f"{r['p_holm']:.4f}",
            ]
            for a in dict.fromkeys(
                [
                    "uniform",
                    b,
                    "fixed",
                    "shuffle_e",
                    "explicit",
                    "latent",
                    "switch",
                    "no_rua",
                    "no_ib",
                    "isolated",
                ]
            )
            for r in tests
            if r["condition"] == "clean" and r["metric"] == "acc" and r["method"] == a
        ],
    ),
    "结果仅覆盖本机预提取特征、固定标签任务和当前划分。测试集在历史实验中已经使用过。本实验不能证明互信息严格增加，也不能直接和原论文端到端榜单比较。",
]
if (ROOT / "diagnostics.csv").exists():
    with (ROOT / "diagnostics.csv").open(encoding="utf-8-sig") as f:
        diag = list(csv.DictReader(f))
    matched = all(
        abs(
            float(r["acc"])
            - records[r["dataset"], "full", int(r["seed"]), "noise90"]["acc"]
        )
        < 1e-6
        for r in diag[:-1]
    )
    if matched and len(diag) == 19:
        report.extend(
            [
                "## 单模态强噪声下的简单风险对照",
                "18 次复跑的 ACC 与主表一致。O 的常数取训练污染强度的期望 0.4，A 和 C 均取 0。下表比较同一模型、同一批测试输入下的平均绝对误差，越小越好。详见 [复跑记录](diagnostics.csv)。",
                table(
                    ["目标", "模型 MAE", "常数 MAE"],
                    [
                        [k.upper()]
                        + [
                            f"{float(diag[-1][key+k]):.4f}"
                            for key in ["mae_", "constant_"]
                        ]
                        for k in "oac"
                    ],
                ),
                f"未加噪模态与加噪模态的 O 输出均值分别是 {float(diag[-1]['o_clean_views']):.5f} 与 {float(diag[-1]['o_noisy_views']):.5f}。均值差不能代替判别能力检验。",
            ]
        )
for k, label in [("acc", "ACC"), ("f1", "Macro-F1")]:
    report.extend(
        [
            f"## 附表 · 干净 {label}（%）",
            table(
                ["方法"] + list(NAMES.values()) + ["均值"],
                [
                    [a] + [entry(a, k=k, d=d) for d in SETS + ["mean"]]
                    for a in MODES_ALL
                ],
            ),
        ]
    )
(ROOT / "RESULTS.md").write_text("\n\n".join(report) + "\n", encoding="utf-8")
print(
    "Complete:",
    len(records),
    "evaluations including same-model intervention.",
    ROOT / "RESULTS.md",
)
