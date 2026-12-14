"""Independent summary of secondary validation. Read only the aggregate validation metrics."""

from itertools import product
from statistics import mean, stdev
import csv
import math
from report import table, pct
from run import ROOT, SETS, SEEDS, CONDITIONS

METHODS = ("uniform", "v2", "v3.1")


def summarize():
    rows = {}
    with (ROOT / "validation_runs.csv").open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            idx = (r["dataset"], r["method"], int(r["seed"]), r["condition"])
            assert idx not in rows
            rows[idx] = r
    assert set(rows) == set(product(SETS, METHODS, SEEDS, CONDITIONS))

    def values(method, metric="acc", condition="clean", dataset="mean"):
        ds = SETS if dataset == "mean" else [dataset]
        vals = [
            mean(float(rows[d, method, s, condition][metric]) for d in ds)
            for s in SEEDS
        ]
        assert all(math.isfinite(x) for x in vals)
        return vals

    def score(*args):
        return mean(values(*args))

    def delta(d):
        x = 100 * (score("v3.1", "acc", "clean", d) - score("v2", "acc", "clean", d))
        return f"{x:+.3f}" if abs(x) >= 0.0005 else "0.000"

    def pm(*args):
        x = values(*args)
        return pct(mean(x)) + " ± " + pct(stdev(x))

    sizes = {d: int(rows[d, "v3.1", 42, "clean"]["n"]) for d in SETS}
    lines = [
        "# v3.1 补充复核 · 六套验证划分",
        f"本表使用 {sum(sizes.values())} 条验证样本，与主报告的测试划分分开统计。保留 18 个既有 v3.1 末轮权重，在原训练划分上按相同种子重训 v2 和均匀融合各 18 次。特征标准化只用训练数据。没有用验证预测改动模型、选择种子、调温度或选轮。验证集来自同一批语料，无法替代新来源的外部验证。",
        "各数据集先按三个种子求均值，综合结果对六套数据等权平均。± 为三个种子的样本标准差，综合值先在每个种子内对六套数据取均值再计算标准差。ACC、Macro-F1、ECE 使用百分数，差值基于未舍入结果。异类换配的供体只从验证划分抽取，标签仅用于构造换配和评估。",
        "## 原始特征",
        table(
            [
                "数据集",
                "验证数",
                "均匀 ACC",
                "v2 ACC",
                "v3.1 ACC",
                "Δ v2（百分点）",
                "v2 F1",
                "v3.1 F1",
                "v2 ECE",
                "v3.1 ECE",
            ],
            [
                [
                    d,
                    str(sizes.get(d, sum(sizes.values()))),
                    pct(score("uniform", "acc", "clean", d)),
                    pct(score("v2", "acc", "clean", d)),
                    pm("v3.1", "acc", "clean", d),
                    delta(d),
                ]
                + [
                    pct(score(m, k, "clean", d))
                    for k in ("f1", "ece")
                    for m in ("v2", "v3.1")
                ]
                for d in [*SETS, "mean"]
            ],
        ),
        "## 八种条件下的 ACC",
        table(
            ["条件", "均匀融合", "v2", "v3.1", "Δ v2（百分点）"],
            [
                [c]
                + [pm(m, "acc", c) for m in METHODS]
                + [f"{100*(score('v3.1','acc',c)-score('v2','acc',c)):+.3f}"]
                for c in CONDITIONS
            ],
        ),
        "## 单路 0.9 噪声的风险误差",
        "评价 O 污染强度、A 熵变化和 C 正常冲突。MAE 越低越好，O 与 A 包括每个样本的所有有效视图，C 包括所有有效模态对。A、C 的监督目标随模型改变。简单参照分别为投影能量、零熵变化、当前冲突。排序率按噪声路与其他有效路配对，平局计半。",
        table(
            ["目标", "v2 MAE", "v3.1 MAE", "v3.1 简单参照"],
            [
                [k]
                + [f"{score(m,'mae_'+k.lower(),'noise90'):.4f}" for m in ("v2", "v3.1")]
                + [f"{score('v3.1',ref,'noise90'):.4f}"]
                for k, ref in zip("OAC", ("energy_mae", "const_a", "current_c"))
            ],
        ),
        f"v3.1 的 O 成对排序率为 {pct(score('v3.1','ordering','noise90'))}%。主测试与此复核均未给出真实自然污染或冲突责任标签。",
    ]
    (ROOT / "VALIDATION.md").write_text("\n\n".join(lines) + "\n", encoding="utf8")
    print(len(rows), "matched validation records")


if __name__ == "__main__":
    summarize()
