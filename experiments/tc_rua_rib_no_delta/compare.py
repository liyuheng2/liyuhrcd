"""Aggregate matched seed-level results. No training data or PyTorch required."""
import argparse
import csv
import json
from html import escape
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import fmean, stdev

ROOT = Path(__file__).resolve().parent
SETS = dict(ch_sims="CH-SIMS", cmu_mosi="CMU-MOSI", mintrec="MIntRec",
            meld_small="MELD-small", iemocap="IEMOCAP", uci_har="UCI HAR")
CONDS = dict(clean="原始输入", noise20="单路噪声 0.2", noise50="单路噪声 0.5",
             noise90="单路噪声 0.9", all90="全路噪声 0.9", missing="缺失一路",
             occlude="随机遮挡", cross="异类换配")
ALL = {**CONDS, "avg8": "八条件平均", "noise7": "七种干扰平均"}
NAMES = dict(no_delta="单输出新版", repair="原完整版", legacy="旧去熵差对照",
             slim="精简版 S", H33="H33", v2="原版 v2", tmc="TMC", pdf="PDF",
             corim="CoRiM", g_prior="G 先验", fixed="零先验", zero_target="B 先验零目标",
             current="G 先验零目标", no_damage="去损害", no_rua="去 RUA",
             no_orth="去正交投影", literal="显式加 ε")
MAIN = tuple(NAMES)[:9]
CONTROL_NAMES = dict(nd_g="改用 G 先验", nd_zero="改用零先验", nd_no_damage="去损害",
                     nd_no_rua="去 RUA", nd_no_orth="去正交投影")
NAMES.update(CONTROL_NAMES)
GROUPS = {"main": range(42, 48), "fresh": range(48, 51)}
FIELDS = dict(acc="ACC", f1="Macro-F1", ece="ECE", nll="NLL", brier="Brier", aurc="AURC")
HIGHER = {"acc", "f1"}
SPLITS = ("test", "val")
KEY_CONDS = ("clean", "avg8", "noise7")
EPS = 1e-9


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def write_csv(name, records):
    dest = ROOT / name
    tmp = dest.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    tmp.replace(dest)


def fingerprints(directory):
    # Compare all file digests and relative names across LF and CRLF manifests.
    lines = (directory / "features.sha256").read_text(encoding="utf-8-sig").splitlines()
    if len(lines) != 18 or len(set(lines)) != 18:
        raise ValueError(f"Expected 18 distinct feature fingerprints in {directory}")
    return sorted(lines)


def read_inputs(history=None, slim=None, legacy=None, controls=False, replication=False):
    obs, params, size = {}, {}, {}
    groups = {g: set() for g in GROUPS}

    def add(path, kind):
        selected = 0
        for row in rows(path):
            mode = "legacy" if kind == "legacy" else row["mode"]
            if kind == "slim" and mode != "slim":
                continue
            if ((mode in CONTROL_NAMES) != (kind in ("controls", "replication"))
                    or (kind == "new" and mode != "no_delta")
                    or (kind == "history" and mode in ("slim", "legacy", "no_delta"))):
                raise ValueError(f"Unexpected model {mode} in {path}")
            d, s, c, sp = row["dataset"], int(row["seed"]), row["condition"], row["split"]
            g = "main" if s in GROUPS["main"] else "fresh"
            key = (g, sp, d, c, mode, s)
            if (s not in GROUPS[g] or row.get("group", g) != g or d not in SETS
                    or sp not in SPLITS or mode not in NAMES or c not in CONDS
                    or key in obs or (kind in ("controls", "legacy") and g != "main")
                    or (kind == "replication" and g != "fresh")):
                raise ValueError(f"Unexpected or duplicate observation {key}")
            n = int(row["n"])
            if n < 1 or size.setdefault((sp, d), n) != n:
                raise ValueError(f"Sample counts differ at {key}")
            if kind == "legacy":
                # The old diagnostic retained both readout rows.
                p = params[d, "no_delta"] + 17
                if history:
                    ref = obs[g, sp, d, c, "repair", s]
                    if any(abs(ref[k] - float(row["repair_" + k])) > 1e-4 for k in FIELDS):
                        raise ValueError(f"Legacy reference differs at {key}")
            else:
                p = int(row["params"])
                if kind in ("controls", "replication") and (
                        p != params[d, "no_delta"] or not 0 <= int(row["changed"]) <= n):
                    raise ValueError(f"Inconsistent control at {key}")
            if p <= 0 or params.setdefault((d, mode), p) != p:
                raise ValueError(f"Parameter counts differ at {key}")
            prefix = "no_delta_" if kind == "legacy" else ""
            val = {k: float(row[prefix + k]) for k in FIELDS}
            if not all(isfinite(x) and x >= 0 for x in val.values()) or any(
                val[k] > 100 + EPS for k in ("acc", "f1", "ece", "aurc")
            ):
                raise ValueError(f"Invalid score at {key}")
            if abs(val["acc"] * n / 100 - round(val["acc"] * n / 100)) > 1e-3:
                raise ValueError(f"ACC is not on the expected percentage scale at {key}")
            obs[key] = val
            groups[g].add(mode)
            selected += 1
        if not selected:
            raise ValueError(f"No matching observations in {path}")

    add(ROOT / "scores.csv", "new")
    for kind, project in (("history", history), ("slim", slim)):
        if project:
            if fingerprints(project) != fingerprints(ROOT):
                raise ValueError(f"Feature fingerprints differ for {kind}")
            add(project / "trials.csv", kind)
    if legacy:
        add(legacy / "scores.csv", "legacy")
    if controls:
        add(ROOT / "controls.csv", "controls")
        if not set(CONTROL_NAMES).issubset(groups["main"]):
            raise ValueError("Missing single-output ablations")
    if replication:
        if not controls:
            raise ValueError("Use --replication with --controls to compare both groups")
        add(ROOT / "replication.csv", "replication")
        if not set(CONTROL_NAMES).issubset(groups["fresh"]):
            raise ValueError("Missing replicated ablations")
    if "no_delta" not in groups["main"]:
        raise ValueError("Main experiment is missing")
    modes = {}
    for g, selected in groups.items():
        if "no_delta" not in selected:
            continue
        modes[g] = [m for m in NAMES if m in selected]
        for sp, d, c, m, s in product(SPLITS, SETS, CONDS, selected, GROUPS[g]):
            if (g, sp, d, c, m, s) not in obs:
                raise ValueError(f"Missing observation {(g, sp, d, c, m, s)}")
    return obs, params, modes


def perm_p(delta):
    """Exact two-sided sign-flip p value. The units are datasets, not seeds."""
    observed = abs(sum(delta))
    count = sum(abs(sum(x * y for x, y in zip(delta, signs))) >= observed - 1e-10
                for signs in product((-1, 1), repeat=len(delta)))
    return count / (2 ** len(delta))


def aggregate(obs, params, modes):
    summary, paired = {}, {}
    for g, methods in modes.items():
        seeds = GROUPS[g]
        for sp, m, d, c in product(SPLITS, methods, (*SETS, "avg"), ALL):
            for s in seeds:
                if d == "avg":
                    vals = [obs[g, sp, ds, c, m, s] for ds in SETS]
                elif c in ("avg8", "noise7"):
                    vals = [obs[g, sp, d, cc, m, s] for cc in CONDS
                            if c == "avg8" or cc != "clean"]
                else:
                    continue
                obs[g, sp, d, c, m, s] = {k: fmean(v[k] for v in vals) for k in FIELDS}
            p = params[d, m] if d != "avg" else fmean(params[ds, m] for ds in SETS)
            item = dict(group=g, split=sp, dataset=d, condition=c, mode=m,
                        seeds=len(seeds), params=p)
            for k in FIELDS:
                seq = [obs[g, sp, d, c, m, s][k] for s in seeds]
                item[k], item[k + "_sd"] = fmean(seq), stdev(seq)
            summary[g, sp, d, c, m] = item
        for sp, c, m, k in product(SPLITS, ALL, methods[1:], FIELDS):
            delta = {d: summary[g, sp, d, c, "no_delta"][k] - summary[g, sp, d, c, m][k]
                     for d in SETS}
            seq = [obs[g, sp, "avg", c, "no_delta", s][k] - obs[g, sp, "avg", c, m, s][k]
                   for s in seeds]
            sign = 1 if k in HIGHER else -1
            wins = sum(v * sign > EPS for v in delta.values())
            ties = sum(abs(v) <= EPS for v in delta.values())
            if abs(fmean(delta.values()) - fmean(seq)) > EPS:
                raise ArithmeticError("Unbalanced aggregation")
            paired[g, sp, c, m, k] = dict(
                group=g, split=sp, condition=c, versus=m, metric=k,
                delta=fmean(seq), sd_seed_delta=stdev(seq), wins=wins, ties=ties,
                losses=len(SETS) - wins - ties, p_two_sided=perm_p(delta.values()), **delta)
    return summary, paired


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

    def save(self):
        (ROOT / "REPORT.md").write_text("\n".join(self.md), encoding="utf-8")
        html = ('<!doctype html><html lang="zh-CN"><meta charset="UTF-8">'
                '<meta name="viewport" content="width=device-width,initial-scale=1">'
                '<title>TC-RUA-RIB 单输出模型比较</title><style>' + STYLE +
                '</style><body><main id="top">' + self.html[0] + '<nav>' +
                "".join(self.links) + '</nav>' + "\n".join(self.html[1:]) + "</main></body></html>")
        (ROOT / "REPORT.html").write_text(html, encoding="utf-8")


def report(summary, paired, modes):
    doc = Report()
    val = lambda g, d, c, m: summary[g, "test", d, c, m]
    primary = [m for m in modes["main"] if m in MAIN]
    labels = [v + (" ↑" if k in HIGHER else " ↓") for k, v in FIELDS.items()]

    def scores(g, d, c, methods):
        def cells(m):
            r = val(g, d, c, m)
            return [NAMES[m]] + [
                f"{r[k]:.5f} ± {r[k + '_sd']:.3f}" if k in HIGHER else f"{r[k]:.5f}"
                for k in FIELDS]
        doc.table(["模型", *labels], [cells(m) for m in methods])

    def by_source(g, ds, c, k, methods):
        r = [val(g, ds, c, m)[k] for m in methods]
        best = (max if k in HIGHER else min)(r)
        return [SETS.get(ds, "六集等权平均")] + [
            f"**{x:.5f}**" if len(methods) > 1 and abs(x-best) <= EPS else f"{x:.5f}" for x in r]

    def pairs(g, methods):
        def difference(x):
            if 0 < abs(x) < 5e-6:
                return f"{x:+.2e}"
            return f"{x:+.5f}"
        lines = []
        for m, c in product(methods[1:], KEY_CONDS):
            a = paired[g, "test", c, m, "acc"]
            metrics = [difference(paired[g, "test", c, m, k]["delta"]) for k in FIELDS]
            lines.append([NAMES[m], ALL[c], *metrics, f"{a['wins']}/{a['ties']}/{a['losses']}",
                          f"{a['p_two_sided']:.5f}"])
        if lines:
            doc.table(["对照", "条件", *["Δ " + k for k in FIELDS.values()],
                       "ACC 胜/平/负", "ACC 双侧 p"], lines)

    doc.heading(1, "TC-RUA-RIB 单输出损害读出模型的配对实验")
    doc.paragraph("新版保留恢复效用条件先验、有符号损害估计和反事实效用对齐。"
                  "损害读出层只有一个输出，移除熵变化校正及其回归损失，直接使用原始预测熵。"
                  "固定 β = γ = 1，评估第 40 轮。")
    doc.paragraph("主试验使用种子 42–47。未注明划分的结果均来自测试集。ACC、Macro-F1、ECE 和 AURC "
                  "以百分数计，差值为百分点。NLL 和 Brier 使用原值。↑ 表示越大越好，↓ 表示越小越好。")
    if "repair" in primary:
        a, b = (paired["main", "test", c, "repair", "acc"] for c in ("clean", "avg8"))
        doc.paragraph(f"相对原完整版，新版原始 ACC 变化 {a['delta']:+.5f} 个百分点，"
                      f"八条件 ACC 变化 {b['delta']:+.5f} 个百分点。"
                      f"按八条件 ACC 比较，六个数据集中有 {b['wins']} 个上升、"
                      f"{b['ties']} 个持平、{b['losses']} 个下降。")
    doc.heading(2, "主试验")
    doc.paragraph("先在每个种子内等权平均指定条件和数据集，再对各个种子求均值与样本标准差。"
                  "八条件包括原始输入，七种干扰平均只统计加入扰动的条件。")
    if len(primary) > 1:
        doc.paragraph("新版由本次单输出结构直接训练。其余行来自已有相同数据划分的对照实验。"
                      "每个对照按数据集、划分、随机种子和测试条件配对。")
    if "legacy" in primary:
        doc.paragraph("旧去熵差对照保留原有双输出层，将熵差输出行固定为零。新版物理删除该行。"
                      "改变张量形状可能改变随机数消耗和浮点归约顺序。两次独立训练的差异不能直接归因于部署转换。")
    if "slim" in primary:
        doc.paragraph("精简版 S 保留熵差校正，去掉损害预测和正交投影。")
    if "tmc" in primary:
        doc.paragraph("TMC、PDF 和 CoRiM 使用统一特征及分类主干复现融合与训练目标。"
                      "结果反映本试验的共同训练预算和数据划分。")
    baselines = ("tmc", "pdf", "corim")
    if all(m in primary for m in baselines):
        doc.heading(3, "新版与每个数据集上 ACC 最高的外部基线")
        doc.paragraph("各行在 TMC、PDF 和 CoRiM 中分别选出该列条件下均值最高的方法。"
                      "差值为新版减该方法，仅用于逐集描述。下方配对检验逐一比较固定方法。")
        def comparison(ds, c):
            best = max(baselines, key=lambda m: val("main", ds, c, m)["acc"])
            acc = val("main", ds, c, "no_delta")["acc"]
            ref = val("main", ds, c, best)["acc"]
            return [f"{acc:.3f}", f"{NAMES[best]} {ref:.3f}", f"{acc-ref:+.3f}"]
        doc.table(["数据集", "原始 ACC", "最高基线", "Δ 原始", "八条件 ACC", "最高基线", "Δ 八条件"],
                  [[name, *comparison(ds, "clean"), *comparison(ds, "avg8")] for ds, name in SETS.items()])
    for c in KEY_CONDS:
        doc.heading(3, ALL[c])
        scores("main", "avg", c, primary)
    if len(primary) > 1:
        doc.heading(2, "配对差异")
        doc.paragraph("Δ 为新版减对照。胜平负按六个数据集分别统计。每个数据集先平均种子差值，"
                      "再枚举六个数据集的 64 种符号组合，计算双侧符号翻转检验。"
                      "p 值未做多重比较校正，仅用于探索，不能据此确认等效。")
        pairs("main", primary)
    doc.heading(2, "逐数据集结果")
    if "repair" in primary:
        doc.heading(3, "新版减原完整版的差值（百分点）")
        cols = [(c, k) for c in ("clean", "avg8") for k in ("acc", "f1", "ece")]
        headers = [("原始 " if c == "clean" else "八条件 ") + FIELDS[k] for c, k in cols]
        doc.table(["数据集", *headers], [
            [name, *[f"{paired['main', 'test', c, 'repair', k][d]:+.5f}" for c, k in cols]]
            for d, name in SETS.items()])
        doc.paragraph("ACC、Macro-F1 差值为正表示新版提高。ECE 差值为负表示新版校准误差下降。")
    if len(primary) > 1:
        doc.paragraph("表中加粗标出当前行未舍入均值的最优值。排名接近时请同时查看各个种子的波动。")
    for c, k in product(("clean", "avg8"), ("acc", "f1", "ece", "aurc")):
        doc.heading(3, ALL[c] + "的 " + FIELDS[k] + (" ↑" if k in HIGHER else " ↓"))
        doc.table(["数据集", *(NAMES[m] for m in primary)],
                  [by_source("main", ds, c, k, primary) for ds in (*SETS, "avg")])
    doc.heading(2, "干扰条件")
    doc.paragraph("每个条件从相同的配对随机流构造。缺失时至少保留一个有效模态。"
                  "异类换配使用同一划分内的类别标签选择供体，预测模型不接收测试标签。")
    for ds in ("avg", *SETS):
        doc.heading(3, SETS.get(ds, "六集等权平均") + " 的 ACC (%)")
        doc.table(["评估条件", *(NAMES[m] for m in primary)],
                  [[ALL[c], *by_source("main", ds, c, "acc", primary)[1:]] for c in ALL])
    if set(CONTROL_NAMES).issubset(modes["main"]):
        doc.heading(2, "单输出模型的五组消融")
        doc.paragraph("从新版出发，每次只改一项。六个数据集各用种子 42–47 重新训练五个变体，"
                      "共 180 次。沿用相同初始化、训练预算和噪声。保留相同的张量形状，"
                      "去损害时停用损害项对打分和损失的贡献，去 RUA 时去掉效用对齐损失。"
                      "这里比较功能贡献，不能据此估算实际剪枝的参数收益。")
        controls = ["no_delta", *CONTROL_NAMES]
        for c in ("clean", "avg8"):
            doc.heading(3, ALL[c])
            scores("main", "avg", c, controls)
            doc.table(["数据集 ACC (%)", *(NAMES[m] for m in controls)],
                      [by_source("main", ds, c, "acc", controls) for ds in SETS])
        doc.heading(3, "消融后改变了多少次预测")
        changes = {m: [0, 0, 0] for m in CONTROL_NAMES}
        for row in rows(ROOT / "controls.csv"):
            if row["split"] == "test":
                counts = changes[row["mode"]]
                counts[0] += int(row["n"])
                counts[1] += int(row["changed"])
                if row["condition"] == "clean":
                    counts[2] += int(row["changed"])
        doc.table(["变体", "八条件预测次数", "类别变化次数", "其中原始输入变化次数", "总变化率"],
                  [[NAMES[m], f"{n:,}", f"{x:,}", f"{clean:,}", f"{100*x/n:.4f}%"]
                   for m, (n, x, clean) in changes.items()])
        doc.paragraph("与同种子新版逐条比较。变化包括改对和改错，同一样本在不同种子及条件下重复计入。"
                      "下表 Δ 为新版减消融变体，正的 Δ ACC 表示保留原模块有益。")
        pairs("main", controls)
        doc.heading(3, "分条件检查先验与 RUA 对校准的影响")
        doc.paragraph("下面各列都是 ECE 原值，数值越小越好。置信度取最大类别概率，使用 10 个等宽分箱。")
        calib = ["no_delta", "nd_g", "nd_zero", "nd_no_rua"]
        doc.table(["条件", *(NAMES[m] for m in calib)],
                  [[ALL[c], *by_source("main", "avg", c, "ece", calib)[1:]] for c in ALL])
    ablations = [m for m in modes["main"] if m not in MAIN and m not in CONTROL_NAMES]
    if ablations:
        doc.heading(2, "历史消融")
        doc.paragraph("下表各项消融基于原完整版训练。它们用于与新版作历史对照。"
                      "单独判断某个模块对新版的影响，需要在新版结构上单独消融该模块。")
        for c in ("clean", "avg8"):
            doc.heading(3, ALL[c])
            scores("main", "avg", c, [m for m in ("no_delta", "repair") if m in primary] + ablations)
    if "fresh" in modes:
        doc.heading(2, "附加种子复核")
        doc.paragraph("种子 48–50 和主试验分开统计。沿用原数据划分，复核仅反映另一批随机初始化及扰动。")
        fresh = [m for m in modes["fresh"] if m not in CONTROL_NAMES]
        for c in ("clean", "avg8"):
            doc.heading(3, ALL[c])
            scores("fresh", "avg", c, fresh)
            doc.table(["数据集 ACC (%)", *(NAMES[m] for m in fresh)],
                      [by_source("fresh", ds, c, "acc", fresh) for ds in SETS])
        pairs("fresh", fresh)
        if set(CONTROL_NAMES).issubset(modes["fresh"]):
            doc.heading(2, "五组消融的独立种子复核")
            doc.paragraph("按同一方案用种子 48–50 补做 90 次训练。两批结果分开报告。"
                          "下表为新版减变体的差值。正的 Δ ACC、负的 Δ ECE 分别表示新版更准、校准误差更小。"
                          "验证集仅用于检查方向。全部结果使用第 40 轮权重，未据此挑选轮次或调整系数。")
            comparisons = [("main", "test"), ("fresh", "test"), ("main", "val"), ("fresh", "val")]
            for c in ("clean", "avg8"):
                doc.heading(3, ALL[c] + " · 跨批次比较")
                doc.table(["新版对比", "指标", "测试 42–47", "测试 48–50", "验证 42–47", "验证 48–50"], [
                    [NAMES[m], "Δ " + FIELDS[k],
                     *[f"{paired[g, sp, c, m, k]['delta']:+.5f}" for g, sp in comparisons]]
                    for m, k in product(CONTROL_NAMES, ("acc", "f1", "ece"))])
                doc.heading(3, ALL[c] + " · 种子 48–50")
                scores("fresh", "avg", c, controls)
                doc.table(["数据集 ACC (%)", *(NAMES[m] for m in controls)],
                          [by_source("fresh", ds, c, "acc", controls) for ds in SETS])
            doc.heading(3, "种子 48–50 的配对差值")
            pairs("fresh", controls)
            doc.heading(3, "去掉 RUA 后的校准变化")
            doc.paragraph("此表以去 RUA 减新版计算 ECE 增幅。正值表示去掉 RUA 后校准误差变大。"
                          "不同干扰条件共享样本，不能视为独立重复。")
            doc.table(["测试条件", "新版 42–47", "去 RUA 42–47", "ECE 增幅",
                       "新版 48–50", "去 RUA 48–50", "ECE 增幅"], [
                [ALL[c], *[v for g in GROUPS for v in (
                    f"{val(g, 'avg', c, 'no_delta')['ece']:.5f}",
                    f"{val(g, 'avg', c, 'nd_no_rua')['ece']:.5f}",
                    f"{-paired[g, 'test', c, 'nd_no_rua', 'ece']['delta']:+.5f}")]]
                for c in ALL])
    checks = ROOT / "verification.json"
    if checks.is_file():
        info = json.loads(checks.read_text(encoding="utf8"))
        doc.heading(2, "部署核验")
        doc.paragraph(f"单输出模型平均训练参数量为 {info['params']:,.1f}，比双输出层减少 17 个参数。"
                      f"部署时只保留后验均值并将正交投影折入读出权重，平均参数量为 {info['deployed']:,.1f}。"
                      "各行分别比较同一批权重转换前后的输出，概率向量有任意浮点差异即记一次。")
        check_rows = []
        for key, label in (("main_test", "单输出 · 主试验"), ("fresh_test", "单输出 · 附加复核")):
            r = info[key]
            check_rows.append([label, f"{r['n']:,}", f"{r['label_changes']:,}",
                               f"{r['prob_changes']:,}", f"{r['max_abs_diff']:.3e}"])
        replay = ROOT / "legacy_replay.json"
        if "legacy" in primary and replay.is_file():
            rec = json.loads(replay.read_text(encoding="utf8"))
            r = rec["deployed"]
            check_rows.append(["旧去熵差对照 · 主试验", f"{r['predictions']:,}",
                               f"{r['prediction_changes']:,}", f"{r['probability_vector_changes']:,}",
                               f"{r['max_abs_probability_difference']:.3e}"])
            if "single_head_retrained" in rec:
                n = rec["single_head_retrained"]["predictions"]
                delta = rec["single_head_retrained"]["prediction_changes"]
                full = rec["full_repair"]["prediction_changes"]
                doc.paragraph(f"另对比独立训练的模型。在 {n:,} 次主试验测试预测中，"
                              f"旧去熵差对照与单输出新版有 {delta:,} 次类别不同，"
                              f"旧去熵差对照与原完整版有 {full:,} 次类别不同。")
        doc.table(["权重来源", "测试预测次数", "类别变化", "概率向量变化", "最大概率绝对差"], check_rows)
        doc.paragraph(f"对 {info['rows']:,} 组验证和测试指标分别用 NumPy 与 PyTorch 核算，"
                      f"未换算百分数前的最大绝对差为 {info['max_metric_error']:.3e}。")
    doc.heading(2, "核对说明")
    doc.paragraph("summary.csv 提供验证集和测试集全部指标、各条件均值、样本标准差和训练参数量。"
                  "paired.csv 提供各对照的六项配对差值、跨种子波动和逐数据集差值。"
                  "差值的种子标准差基于同一随机种子下的配对差计算。")
    if "legacy" in primary:
        doc.paragraph("旧去熵差对照沿用双输出参数量。其评估文件未单列模型参数，按新版增加一行 16 个权重和 1 个偏置计算。")
        if "repair" in primary:
            doc.paragraph("旧去熵差对照的评分表中附有原完整版指标。按每个数据集、种子、划分和条件核验，"
                          "六项指标与原完整版历史记录的绝对差均不超过 0.0001。")
    doc.save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, help="Full recovery-IB project with trials.csv")
    parser.add_argument("--slim", type=Path, help="TC-RUA-RIB-S project with trials.csv")
    parser.add_argument("--legacy", type=Path, help="Two-output disabled-head experiment with scores.csv")
    parser.add_argument("--controls", action="store_true", help="Include controls.csv from ablate.py")
    parser.add_argument("--replication", action="store_true", help="Also include controls for seeds 48-50")
    args = parser.parse_args()
    obs, params, modes = read_inputs(**vars(args))
    n = len(obs)
    summary, paired = aggregate(obs, params, modes)
    write_csv("summary.csv", list(summary.values()))
    if paired:
        write_csv("paired.csv", list(paired.values()))
    else:
        # Always replace an earlier comparison even if only the new model was supplied.
        keys = ["group", "split", "condition", "versus", "metric", "delta", "sd_seed_delta",
                "wins", "ties", "losses", "p_two_sided", *SETS]
        with (ROOT / "paired.csv").open("w", encoding="utf-8-sig", newline="") as f:
            csv.writer(f).writerow(keys)
    report(summary, paired, modes)
    print(f"Compared {n} observations, {len(summary)} summaries, {len(paired)} paired tests")


if __name__ == "__main__":
    main()
