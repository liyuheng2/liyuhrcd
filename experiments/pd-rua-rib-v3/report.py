"""Aggregate paired seed-level measurements with equal dataset weights."""
import csv
import json
from pathlib import Path
from statistics import mean, stdev
from itertools import product
ROOT=Path(__file__).resolve().parent
sets="ch_sims cmu_mosi mintrec meld_small iemocap".split()
methods="full uniform pdf filtered_tmc no_kl no_energy no_rua fixed_uniform no_ib previous_direct tmc".split()
conditions="clean noise20 noise50 noise90 missing cross".split()
seeds=(42,43,44)

def write_csv(name, rows):
    with (ROOT/name).open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)

def main():
    rows=[]
    for dataset,method,seed in product(sets,methods,seeds):
        records=json.loads((ROOT/"results"/f"{dataset}-{method}-{seed}.json").read_text())
        assert [r["condition"] for r in records]==conditions
        rows.extend(dict(dataset=dataset,method=method,seed=seed,**r) for r in records)
    write_csv("runs.csv",rows)
    indexed={(r["dataset"],r["method"],r["seed"],r["condition"]):r for r in rows}
    paired=[]
    for dataset,method,condition in product(sets,methods[1:],conditions):
        for metric in ["acc","f1","nll","ece","cal_nll","cal_ece"]:
            delta=[indexed[dataset,"full",seed,condition][metric]-indexed[dataset,method,seed,condition][metric] for seed in seeds]
            paired.append(dict(dataset=dataset,comparator=method,condition=condition,metric=metric,
                               mean_difference=mean(delta),sd_difference=stdev(delta),
                               **{f"seed_{s}":v for s,v in zip(seeds,delta)}))
    write_csv("paired.csv",paired)
    groups=[]
    for dataset,method,condition in product(sets,methods,conditions):
        subset=[r for r in rows if (r["dataset"],r["method"],r["condition"])==(dataset,method,condition)]
        stats={}
        for key in subset[0]:
            if key in ("dataset","method","seed","condition"): continue
            values=[r[key] for r in subset]
            stats[key]=mean(values)
            stats[key+"_sd"]=stdev(values)
        groups.append(dict(dataset=dataset,method=method,condition=condition,**stats))
    write_csv("summary.csv",groups)
    def value(method,condition,key,dataset=None):
        return mean(r[key] for r in groups if r["method"]==method and r["condition"]==condition and (dataset is None or dataset==r["dataset"]))
    lines=["# 五数据集验证结果","","每个格子先对三个种子取均值，再对五个数据集等权平均。Macro-F1 以百分数表示。","","| 方法 | 干净 | 轻噪声 | 中噪声 | 重噪声 | 缺一模态 | 跨类换配 |","|---|---:|---:|---:|---:|---:|---:|"]
    for method in methods:
        lines.append("| "+method+" | "+" | ".join(f"{100*value(method,c,'f1'):.2f}" for c in conditions)+" |")
    lines+=["","## 完整模型逐数据集结果","","Δ 为完整模型减对照，单位为 Macro-F1 百分点。风险与能量 AUROC 均在单模态重噪声场景测量。","","| 数据集 | 干净 ACC | 干净 F1 | Δ 均匀 | Δ PDF | Δ 过滤 TMC | 风险 AUROC | 能量 AUROC |","|---|---:|---:|---:|---:|---:|---:|---:|"]
    for d in sets:
        f=value("full","clean","f1",d)
        nums=[100*value("full","clean","acc",d),100*f]+[100*(f-value(m,"clean","f1",d)) for m in ("uniform","pdf","filtered_tmc")]+[value("full","noise90",k,d) for k in ("risk_auc","energy_auc")]
        lines.append("| "+d+" | "+" | ".join(f"{x:.3f}" for x in nums)+" |")
    lines+=["","## 校准和同检查点对照","","| 条件 | NLL 原始 → 校准 | ECE 原始 → 校准 | 完整模型切换等权后的 F1 变化（百分点） |","|---|---:|---:|---:|"]
    for c in conditions:
        v=lambda key:value("full",c,key)
        lines.append(f"| {c} | {v('nll'):.4f} → {v('cal_nll'):.4f} | {v('ece'):.4f} → {v('cal_ece'):.4f} | {100*(v('switch_uniform_f1')-v('f1')):+.2f} |")
    (ROOT/"RESULTS.md").write_text("\n".join(lines)+"\n",encoding="utf8")

if __name__=="__main__": main()
