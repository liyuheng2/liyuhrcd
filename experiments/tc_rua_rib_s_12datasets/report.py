"""Rebuild the twelve-dataset analysis from evaluate.py's scores.csv (stdlib only)."""
import argparse
import csv
from html import escape
from itertools import product
from math import fsum, isfinite
from pathlib import Path
from statistics import fmean, stdev

ROOT = Path(__file__).resolve().parent / "results"
NAMES = dict(m3ed="M3ED", crema_d="CREMA-D", msp_improv="MSP-IMPROV", samsemo="SAMSEMO",
             msp_podcast="MSP-Podcast", cmu_mosei4="CMU-MOSEI-4", scene15="Scene15",
             caltech101="Caltech101", cub="CUB-10", animal="Animal", aloi="ALOI-100", nus="NUS-WIDE-OBJECT")
DATA = tuple(NAMES)
GROUPS = dict(avg=DATA, emotion=DATA[:6], benchmark=DATA[6:])
NAMES.update(avg="十二集", emotion="情感六集", benchmark="多视图六集")
LABELS = dict(full="TC-RUA-RIB-S", tmc="TMC", pdf="PDF", corim="CoRiM",
              g_prior="改用 G 先验", zero_prior="零先验", b_target="改用 B 目标",
              no_ib="去 IB 损失", no_rua="去 RUA 损失", no_h="H 置零", no_j="J 置零",
              no_res="去等权残差", prob_only="仅概率路径", logits_only="仅 logits 路径",
              uniform="等权纯分类")
MODES = tuple(LABELS)
METHODS, BASE, ABL = MODES[:4], MODES[1:4], MODES[4:]
CONDITIONS = dict(clean="原始", noise20="单路 σ0.2", noise50="单路 σ0.5",
                  noise90="单路 σ0.9", all90="全路 σ0.9", missing="缺一路",
                  occlude="遮挡", cross="跨类替换")
COND = tuple(CONDITIONS)
EXTRA = dict(avg8=COND, noise7=COND[1:])
CONDITIONS.update(avg8="八条件", noise7="七干扰")
SPLITS, SEEDS = ("test", "val"), (42, 43, 44)
METRICS = dict(acc="ACC ↑", f1="Macro-F1 ↑", ece="ECE ↓", nll="NLL ↓",
               brier="Brier ↓", aurc="AURC ↓")
HIGHER = ("acc", "f1")
SCOPES = ("clean", "avg8", "noise7")
EPS = 1e-10


def read_scores(path):
    expected = set(product(SPLITS, DATA, COND, MODES, SEEDS))
    obs, size, params = {}, {}, {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for line, row in enumerate(csv.DictReader(stream), 2):
            s, d, m = row["split"], row["dataset"], row["mode"]
            key = (s, d, row["condition"], m, int(row["seed"]))
            if key not in expected:
                raise ValueError(f"Unexpected or duplicate score at line {line}: {key}")
            expected.remove(key)
            n, p = int(row["n"]), int(row["params"])
            if n < 1 or size.setdefault((s, d), n) != n:
                raise ValueError(f"Invalid or inconsistent sample counts: {key}")
            if p < 1 or params.setdefault((d, m), p) != p:
                raise ValueError(f"Invalid or inconsistent parameter counts: {key}")
            values = {k: float(row[k]) for k in METRICS}
            for k, v in values.items():
                cap = {"nll": 20., "brier": 2.}.get(k, 100.)
                if not isfinite(v) or not 0 <= v <= cap + 1e-4:
                    raise ValueError(f"Invalid {k} at line {line}: {v}")
            obs[key] = values
    if expected:
        raise ValueError(f"Missing {len(expected)} evaluation rows, e.g. {min(expected)}")
    return obs, size, params


def average(records):
    return {k: fmean(r[k] for r in records) for k in METRICS}


def summarize(obs, size, params):
    # Reduce conditions first, then datasets, before estimating variation across seeds.
    for s, d, c, m, seed in product(SPLITS, DATA, EXTRA, MODES, SEEDS):
        obs[s, d, c, m, seed] = average([obs[s, d, j, m, seed] for j in EXTRA[c]])
    for s, d, c, m, seed in product(SPLITS, GROUPS, CONDITIONS, MODES, SEEDS):
        obs[s, d, c, m, seed] = average([obs[s, i, c, m, seed] for i in GROUPS[d]])
    stats = {}
    for s, d, c, m in product(SPLITS, NAMES, CONDITIONS, MODES):
        members = GROUPS.get(d, (d,))
        row = dict(split=s, dataset=d, condition=c, mode=m, seeds=len(SEEDS),
                   n=sum(size[s, i] for i in members),
                   params=fmean(params[i, m] for i in members))
        for k in METRICS:
            scores = [obs[s, d, c, m, seed][k] for seed in SEEDS]
            row[k], row[k + "_sd"] = fmean(scores), stdev(scores)
        stats[s, d, c, m] = row
    return stats


def sign_flip(diffs):
    """Exact, two-sided randomization test of the equal-dataset mean difference."""
    cutoff = abs(fsum(diffs)) - EPS
    totals = [0.]
    for delta in diffs:
        totals = [v + delta for v in totals] + [v - delta for v in totals]
    return sum(abs(v) >= cutoff for v in totals) / len(totals)


def compare(obs, stats):
    pairs = {}
    for s, c, k, family in product(SPLITS, CONDITIONS, METRICS, (BASE, ABL)):
        batch = []
        for m in family:
            diffs = {d: stats[s, d, c, "full"][k] - stats[s, d, c, m][k] for d in DATA}
            signed = [v if k in HIGHER else -v for v in diffs.values()]
            by_seed = [obs[s, "avg", c, "full", seed][k] - obs[s, "avg", c, m, seed][k]
                       for seed in SEEDS]
            row = dict(split=s, condition=c, versus=m, metric=k, delta=fmean(diffs.values()),
                       sd_seed_delta=stdev(by_seed), wins=sum(v > EPS for v in signed),
                       ties=sum(abs(v) <= EPS for v in signed), losses=sum(v < -EPS for v in signed),
                       p_two_sided=sign_flip(diffs.values()), p_holm=None, **diffs)
            batch.append(row)
            pairs[s, c, m, k] = row
        adjusted = 0.
        for i, row in enumerate(sorted(batch, key=lambda r: r["p_two_sided"])):
            adjusted = max(adjusted, min(1., (len(batch) - i) * row["p_two_sided"]))
            row["p_holm"] = adjusted
    return pairs


def write_csv(path, results):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(next(iter(results.values()))))
        writer.writeheader()
        writer.writerows(results.values())


STYLE = """
*{box-sizing:border-box} body{font:15px/1.65 'Segoe UI','Microsoft YaHei',sans-serif;
color:#162f43;background:#f3f6f8;margin:0} main{max-width:1220px;padding:24px 32px 50px;
margin:auto;background:white} h1{font-size:28px;line-height:1.4} h2{color:#05635e;
margin:30px 0 10px;border-top:2px solid #9ec8c7;padding-top:16px} h3{margin:22px 0 8px}
p{margin:10px 0;color:#345267} .wrap{overflow:auto;margin:10px 0 20px}
table{font-size:14px;border-collapse:separate;border-spacing:0;width:100%;
font-variant-numeric:tabular-nums;white-space:nowrap} th,td{padding:7px 11px;
text-align:right;border-bottom:1px solid #e0e6ea} th{background:#233b50;color:white}
th:first-child,td:first-child{text-align:left;position:sticky;left:0}
td:first-child{background:#f1f6f9;font-weight:600} tr:hover td{background:#edf7f7}
strong{color:#09655b} nav{display:flex;gap:14px;flex-wrap:wrap;font-size:14px;
padding:10px 0} a{color:#19678a} h2 a{font-weight:400;font-size:12px;margin-left:14px}
@media(max-width:660px){main{padding:10px} h1{font-size:23px} td,th{padding:6px}}
@media print{main{padding:0}nav,h2 a{display:none} .wrap{overflow:visible}
h2,h3{break-after:avoid} table{font-size:9pt;break-inside:avoid}td,th{padding:3px 5px}
th{color:#112b36}td:first-child,th:first-child{position:static} @page{size:landscape;margin:12mm}}
"""


class Report:
    def __init__(self):
        self.md, self.html, self.links = [], [], []

    def heading(self, level, text):
        self.md.extend(["#" * level + " " + text, ""])
        tag = f"h{level}"
        anchor, up = "", ""
        if level == 2:
            link = f"s{len(self.links)}"
            anchor = f' id="{link}"'
            self.links.append(f'<a href="#{link}">{escape(text)}</a>')
            up = '<a href="#top">回到顶部</a>'
        self.html.append(f"<{tag}{anchor}>{escape(text)}{up}</{tag}>")

    def paragraph(self, text):
        self.md.extend([text, ""])
        self.html.append("<p>" + escape(text) + "</p>")

    def table(self, header, rows_):
        def md_row(cells):
            return "| " + " | ".join(cells) + " |"
        self.md.extend([md_row(header), md_row(["---"] + ["---:"] * (len(header) - 1))])
        self.html.append('<div class="wrap"><table><thead><tr>' +
                         "".join("<th>" + escape(h) + "</th>" for h in header) +
                         "</tr></thead><tbody>")
        for row in rows_:
            if len(header) != len(row):
                raise ValueError("Unexpected number of columns")
            self.md.append(md_row(row))
            self.html.append("<tr>" + "".join(
                "<td><strong>" + escape(v[2:-2]) + "</strong></td>"
                if v.startswith("**") else "<td>" + escape(v) + "</td>" for v in row) + "</tr>")
        self.md.append("")
        self.html.append("</tbody></table></div>")

    def save(self, path):
        (path / "REPORT.md").write_text("\n".join(self.md), encoding="utf-8")
        html = ('<!doctype html><html lang="zh-CN"><meta charset="UTF-8">'
                '<meta name="viewport" content="width=device-width,initial-scale=1">'
                '<title>TC-RUA-RIB-S · 十二集对照与消融</title><style>' + STYLE +
                '</style><body><main id="top">' + self.html[0] + '<nav>' +
                "".join(self.links) + '</nav>' + "\n".join(self.html[1:]) + "</main></body></html>")
        (path / "REPORT.html").write_text(html, encoding="utf-8")


def fmt(row, k):
    return f"{row[k]:.3f} ± {row[k + '_sd']:.3f}"


def signed(v):
    if abs(v) <= EPS:
        return "0.000"
    return f"{v:+.3f}" if abs(v) >= .0005 else ("+<0.0005" if v > 0 else "−<0.0005")


def rank_cells(scores, k="acc", sd=False):
    best = (max if k in HIGHER else min)(r[k] for r in scores)
    cells = []
    for r in scores:
        text = fmt(r, k) if sd else f"{r[k]:.3f}"
        cells.append("**" + text + "**" if abs(r[k] - best) <= EPS else text)
    return cells


def detail(stats, d, c, k="acc"):
    data = [stats["test", d, c, m] for m in METHODS]
    strongest = (max if k in HIGHER else min)(r[k] for r in data[1:])
    names = "、".join(LABELS[m] for m, r in zip(BASE, data[1:]) if abs(r[k] - strongest) <= EPS)
    return names, data[0][k] - strongest


def pair_table(r, pairs, family, c, k):
    rows = []
    for m in family:
        rec = pairs["test", c, m, k]
        rows.append([LABELS[m], signed(rec["delta"]), f"{rec['sd_seed_delta']:.3f}",
                     f"{rec['wins']} / {rec['ties']} / {rec['losses']}",
                     f"{rec['p_two_sided']:.5f}", f"{rec['p_holm']:.5f}",
                     signed(pairs["val", c, m, k]["delta"])])
    r.table(["对照", "测试 Δ", "Δ 种子 SD", "胜 / 平 / 负", "双侧 p", "Holm p", "验证 Δ"], rows)


def dataset_table(r, stats, d):
    r.heading(2, NAMES[d])
    n = stats["test", d, "clean", "full"]["n"]
    text = [f"测试样本 {n:,} 个。"]
    for c in SCOPES:
        names, diff = detail(stats, d, c)
        text.append(f"{CONDITIONS[c]} ACC 相对最强基线 {names} 的差值为 {signed(diff)} 个百分点。")
    r.paragraph("".join(text))
    r.table(["方法", "范围", *METRICS.values()],
            [[LABELS[m], CONDITIONS[c], *[fmt(stats["test", d, c, m], k) for k in METRICS]]
             for c in SCOPES for m in METHODS])
    r.heading(3, "逐条件 ACC 与校准")
    rows = []
    for c in COND:
        scores = [stats["test", d, c, m] for m in METHODS]
        rows.append([CONDITIONS[c], *rank_cells(scores), *rank_cells(scores, "ece")])
    r.table(["条件"] + [f"{LABELS[m]} {k}" for k in ("ACC", "ECE") for m in METHODS], rows)
    r.heading(3, "消融对照")
    rows = []
    for m in ABL:
        row = [LABELS[m]]
        for c in SCOPES:
            other = stats["test", d, c, m]
            row += [fmt(other, "acc"), signed(stats["test", d, c, "full"]["acc"] - other["acc"])]
        for k in ("f1", "ece"):
            row.append(signed(stats["test", d, "avg8", "full"][k] - stats["test", d, "avg8", m][k]))
        rows.append(row)
    r.table(["消融项", "原始 ACC", "Δ", "八条件 ACC", "Δ", "七干扰 ACC", "Δ",
             "八条件 ΔF1", "八条件 ΔECE"], rows)


def difference_chart(r, stats):
    """Diverging per-task differences. The table below contains all numbers in text."""
    diffs = [(d, *detail(stats, d, "avg8")) for d in DATA]
    limit = max(1., max(abs(v) for _, _, v in diffs))
    parts = ['<figure style="margin:22px 0"><figcaption><b>八条件准确率相对逐集最强基线的差值</b>'
             '　单位为百分点，左侧落后，右侧领先</figcaption>']
    for d, name, diff in diffs:
        width = 48 * abs(diff) / limit
        side = "left" if diff >= 0 else "right"
        color = "#0b7569" if diff >= 0 else "#b45128"
        parts.append('<div style="display:grid;grid-template-columns:minmax(98px,22%) 1fr 70px;'
                     'align-items:center;gap:9px;font-size:13px;margin:3px 0">'
                     f'<span>{escape(NAMES[d])}</span><div title="{escape(name)}" style="position:relative;'
                     'height:18px;background:#eef2f4;border-radius:2px">'
                     '<i style="position:absolute;left:50%;height:100%;border-left:1px solid #8298a7"></i>'
                     f'<i style="position:absolute;{side}:50%;width:{width:.4f}%;height:100%;background:{color}">'
                     f'</i></div><b style="text-align:right;color:{color}">{escape(signed(diff))}</b></div>')
    r.html.append("".join(parts) + "</figure>")


def audit_table(r, path, stats):
    source = path / "fusion_audit.csv"
    if not source.exists():
        return
    with source.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    keys = {(v["dataset"], v["condition"], int(v["seed"])) for v in rows}
    if len(keys) != len(rows) or keys != set(product(DATA, COND, SEEDS)):
        raise ValueError("Replay grid mismatch")
    for d, c in product(DATA, COND):
        acc = fmean(float(v["acc"]) for v in rows if v["dataset"] == d and v["condition"] == c)
        if abs(stats["test", d, c, "full"]["acc"] - acc) > 1e-8:
            raise ValueError("Outdated replay file")
    r.heading(2, "固定模型，单独检验动态权重")
    r.paragraph("对完整模型的同一组单路输出分别使用动态权重和等权，保持双路径、模型参数和测试输入相同。"
                "这项补充分析只切换推理权重。上面的等权纯分类则从头重训，二者回答不同的问题。"
                "权重移幅为最终权重相对等权的总变差距离乘 100，预测改变指最高概率类别发生变化的样本比例。"
                "改对和改错都以等权预测为起点，以全部样本为分母。两者之差是准确率净增量。")
    columns = ("tv", "changed_class", "acc", "forced_equal_acc", "corrected", "spoiled", "gain")
    def tab(groups):
        out = []
        for label, subset in groups:
            vals = [fmean(float(v[k]) for v in subset) for k in columns]
            out.append([label, *[f"{v:.3f}" for v in vals[:-1]], signed(vals[-1])])
        r.table(["范围", "权重移幅", "预测改变 %", "动态 ACC", "等权 ACC", "改对 %", "改错 %", "净增量"], out)
    tab([("总平均", rows)] + [(CONDITIONS[c], [v for v in rows if v["condition"] == c]) for c in COND])
    tab([(NAMES[d], [v for v in rows if v["dataset"] == d]) for d in DATA])


def report(stats, pairs, path):
    r = Report()
    r.heading(1, "TC-RUA-RIB-S · 十二集对照与消融")
    r.paragraph("固定 β = γ = 1。每个数据集以 42、43、44 三个种子分别训练完整模型、三个复现基线和十一种消融。"
                "除标注为验证集的列外，均为测试集结果。各数据集有独立章节，可从目录跳转。")
    r.heading(2, "主要结果")
    for c in SCOPES:
        deltas = {d: detail(stats, d, c)[1] for d in DATA}
        wins = sum(v > EPS for v in deltas.values())
        losses = sum(v < -EPS for v in deltas.values())
        scope = dict(clean="按原始输入评估", avg8="等权平均八种条件", noise7="仅平均七种干扰")[c]
        r.paragraph(f"{scope}，完整模型的十二集平均 ACC 为 "
                    f"{fmt(stats['test', 'avg', c, 'full'], 'acc')}%。"
                    f"逐集与 ACC 最高的基线比较，完整模型在 {wins} 集领先，"
                    f"{len(DATA) - wins - losses} 集持平，{losses} 集落后。"
                    f"平均差值为 {signed(fmean(deltas.values()))} 个百分点。")
    difference_chart(r, stats)
    r.paragraph("八条件包含原始输入和七种干扰，七干扰只对后七项取平均。逐集最强基线按同一条件和指标选出，"
                "是描述性参照，不能视为一个可部署的方法。多视图特征可能来自同一图像，应与情感多模态任务分开解读。")
    r.paragraph("均值 ± 样本标准差来自三个种子。先在同一种子内等权平均条件，再等权平均数据集，最后跨种子统计。"
                "ACC、Macro-F1、ECE、AURC 均乘 100，差值单位为百分点。NLL、Brier 保留原量纲。"
                "Δ 一律为完整模型减对照，ACC 和 Macro-F1 正值更好，其余四项负值更好。"
                "加粗表示同一行同一指标的最佳均值，排名和胜负使用未舍入值，绝对差不超过 10⁻¹⁰ 计平。")
    for c in SCOPES:
        r.heading(3, CONDITIONS[c] + " · 分类、校准与选择性风险")
        r.table(["方法", *METRICS.values()],
                [[LABELS[m], *[fmt(stats["test", "avg", c, m], k) for k in METRICS]] for m in METHODS])
    r.heading(3, "任务分组与扰动强度")
    r.table(["范围", *[LABELS[m] + " ACC" for m in METHODS], "Δ 对最强均值基线"],
            [[NAMES[d] + " · " + CONDITIONS[c],
              *rank_cells([stats["test", d, c, m] for m in METHODS], sd=True),
              signed(detail(stats, d, c)[1])]
             for d in GROUPS for c in (CONDITIONS if d == "avg" else SCOPES)])
    r.heading(2, "逐集基线对照")
    for c in SCOPES:
        r.heading(3, CONDITIONS[c] + " · ACC")
        r.table(["数据集", *[LABELS[m] for m in METHODS], "最强基线", "Δ"],
                [[NAMES[d], *rank_cells([stats["test", d, c, m] for m in METHODS], sd=True),
                  detail(stats, d, c)[0], signed(detail(stats, d, c)[1])] for d in DATA])
    r.heading(2, "配对检验")
    r.paragraph("先按种子求各数据集均值，再用十二个配对差做双侧符号翻转检验，枚举 4,096 种方向，以均值的绝对值为统计量。"
                "胜、平、负按指标优劣计数。Δ 种子 SD 衡量同一种子下十二集平均差值的波动。验证 Δ 仅供核对方向。")
    r.paragraph("Holm 校正在每个划分、条件和指标内对三个基线或十一种消融分别进行，没有跨条件、指标或分析阶段校正。"
                "检验依赖零假设下各集差值符号独立且可交换，相关任务可能不满足这一假设。三种子共用数据划分，"
                "同一测试样本也会在多种干扰中重复出现。结果属于探索性证据，无法据此判断单个数据集的显著性，"
                "也无法用较大的 p 值证明模块等效或无用。")
    for c, k in [(c, "acc") for c in SCOPES] + [("avg8", k) for k in ("f1", "ece", "aurc")]:
        r.heading(3, CONDITIONS[c] + " · " + METRICS[k])
        pair_table(r, pairs, BASE, c, k)
    r.heading(2, "消融实验")
    r.paragraph("完整模型以 B 为先验均值、G 为权重对齐目标。零先验仅将先验均值置零。"
                "H、J 置零只改变相应的后验输入。等权纯分类同时去除多项机制，无法将其差值归给单个模块。"
                "消融均单独重训。对照准确率高于完整模型时，ΔACC 为负。")
    r.table(["实验编码", "模型或改动", "原始 ACC", "八条件 ACC", "七干扰 ACC", "八条件 F1",
             "八条件 ECE", "八条件 AURC"],
            [[m, LABELS[m], *[fmt(stats["test", "avg", c, m], "acc") for c in SCOPES],
              *[fmt(stats["test", "avg", "avg8", m], k) for k in ("f1", "ece", "aurc")]]
             for m in ("full", *ABL)])
    for c in SCOPES:
        r.heading(3, CONDITIONS[c] + " · ACC 消融差值")
        pair_table(r, pairs, ABL, c, "acc")
    audit_table(r, path, stats)
    for d in DATA:
        dataset_table(r, stats, d)
    r.heading(2, "实验与复核说明")
    r.paragraph("TMC、PDF、CoRiM 是统一特征与骨干设定下的复现，原论文的输入、预处理和超参数可能不同。"
                "各方法使用同一训练数据和噪声日程，Adam 学习率 0.001，主干更新 35 轮。完整模型先预热 5 轮，"
                "冻结主干训练后验 5 轮，再联合训练 30 轮。基线、等权纯分类和去 IB 损失跳过后验更新阶段，"
                "因此总优化步数和计算成本存在差异。采用最终权重，无验证集择优。")
    r.paragraph("评估在标准化特征上进行。同一数据集、划分和种子下，各方法共用扰动样本。"
                "单路高斯噪声标准差为 0.2、0.5、0.9，全路噪声标准差为 0.9。缺一路移除一个可用输入，"
                "遮挡将一路中每一维以 50% 概率置零，跨类替换从不同标签的样本抽取一路特征。"
                "标签只参与构造跨类压力测试和评分，模型预测不接收标签。只有一路可用时跳过单路干扰。"
                "这些是人为设定的特征干扰，无法直接代表真实设备故障或部署分布。")
    r.paragraph("Macro-F1 等权平均所有类别。以最大预测概率为置信度，ECE 用十个等宽区间衡量平均校准误差。"
                "AURC 在按置信度降序保留样本时平均各覆盖率的错误率。NLL 为平均负对数似然，"
                "Brier 为预测概率与独热目标的平方差之和再按样本平均。")
    r.table(["数据集", "验证样本", "测试样本", *[LABELS[m] + " 参数" for m in METHODS]],
            [[NAMES[d], *[f"{stats[s, d, 'clean', 'full']['n']:,}" for s in ("val", "test")],
              *[f"{stats['test', d, 'clean', m]['params']:,.0f}" for m in METHODS]] for d in DATA])
    r.paragraph("参数量为训练模型中登记的全部参数。scores.csv 含逐次评分。summary.csv 给出每个划分、数据集、"
                "条件和方法的均值及种子标准差，avg、emotion、benchmark 分别代表十二集、情感六集、多视图六集，"
                "avg8 和 noise7 分别代表八条件和七干扰。分组行的 n 仅按数据集加总一次，参数量取算术平均。"
                "paired.csv 按划分、条件、对照和指标给出十二集平均差值、种子标准差、胜平负、双侧 p、"
                "Holm 校正值和十二个逐集差值。")
    r.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT, help="Folder containing scores.csv")
    path = parser.parse_args().out
    obs, size, params = read_scores(path / "scores.csv")
    stats = summarize(obs, size, params)
    pairs = compare(obs, stats)
    write_csv(path / "summary.csv", stats)
    write_csv(path / "paired.csv", pairs)
    report(stats, pairs, path)
    print(f"Saved {len(stats)} summary rows, {len(pairs)} contrasts, REPORT.md and REPORT.html to {path}")


if __name__ == "__main__":
    main()
