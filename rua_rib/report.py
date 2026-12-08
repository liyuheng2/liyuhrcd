"""Generate tables from individual runs. Missing combinations fail loudly."""
import json, statistics as st
from run import ROOT, SETS, MODES, BASE

seeds=[42,43,44]
methods=MODES+['gate','qmf']
baselines=BASE+['gate','qmf']
conditions=['clean','noise20','noise50','noise90','missing','all90']
names=['CH-SIMS','CMU-MOSI','MIntRec','MELD','UPMC Food-101']
data={}
for ds in SETS:
    for method in methods:
        for seed in seeds:
            res=json.loads((ROOT/'results'/f'{ds}-{method}-{seed}.json').read_text())
            assert sorted(res)==sorted(conditions)
            for c,metrics in res.items():
                data[ds,method,seed,c]=metrics
    records={f'{m}-{s}':{c:data[ds,m,s,c] for c in conditions} for m in methods for s in seeds}
    (ROOT/(ds+'.json')).write_text(json.dumps(records,allow_nan=False,indent=1),encoding='utf8')

def values(d,m,c='clean',k='acc'):
    return [data[d,m,s,c][k] for s in seeds]

def mean(*args):
    return st.mean(values(*args))

def fmt(v):
    return f'{100*st.mean(v):.2f} ± {100*st.stdev(v):.2f}'

def macro(m,c,k='acc'):
    return st.mean(mean(d,m,c,k) for d in SETS)

lines=['# RUA-RIB 实测结果','',
       '五个数据集、16 种方法、3 个随机种子，共 240 次训练。每次训练后评估 6 种测试条件。各数据集等权，准确率和宏 F1 使用百分数，± 表示种子间样本标准差。','']
def table(cols,rows):
    lines.extend(['| '+' | '.join(cols)+' |','|'+'---|'*len(cols)])
    for row in rows:
        lines.append('| '+' | '.join(row)+' |')
    lines.append('')

lines+=['## 各数据集的干净测试集表现','',
        '每行选取平均准确率最高的基线作描述性比较，差值为完整模型减该基线。该列使用测试集事后排序，不能作为模型选择策略。','']
rows=[]
for d,n in zip(SETS,names):
    b=max(baselines,key=lambda m:mean(d,m))
    rows.append([n,fmt(values(d,'full')),fmt(values(d,'full','clean','f1')),b,fmt(values(d,b)),f"{100*(mean(d,'full')-mean(d,b)):+.2f}"])
table(['数据集','完整模型 Acc','完整模型宏 F1','最高基线','基线 Acc','差值（百分点）'],rows)
lines+=['## 五数据集等权平均','', 'noise20、50、90 分别对一个随机可用模态加入标准差 0.2、0.5、0.9 的高斯噪声。missing 随机移除一个模态，至少保留一个。all90 对所有可用模态加噪。最后三列在干净集上计算，NLL 与 ECE 越低越好。','']
table(['方法']+conditions+['宏 F1','NLL','ECE'],[[m]+[f'{100*macro(m,c):.2f}' for c in conditions]+[f"{100*macro(m,'clean','f1'):.2f}",f"{macro(m,'clean','nll'):.4f}",f"{macro(m,'clean','ece'):.4f}"] for m in ['full']+baselines+MODES[7:]])
lines+=['## 配对消融','', '完整模型减去对照的准确率（百分点）。正值表示完整模型更高。最后一列按数据集统计干净集的胜、平、负，先对三个种子求平均。','']
rows=[]
for m in ['uniform']+MODES[7:]:
    diffs=[mean(d,'full')-mean(d,m) for d in SETS]
    rows.append([m]+[f"{100*(macro('full',c)-macro(m,c)):+.3f}" for c in conditions]+['/'.join(str(sum(f(x) for x in diffs)) for f in (lambda x:x>1e-7,lambda x:abs(x)<=1e-7,lambda x:x< -1e-7))])
table(['对照']+conditions+['胜/平/负'],rows)
lines+=['## 完整模型风险诊断','', 'O、熵差、正常冲突三列为对应目标的平均绝对误差。效用首选一致率只统计至少有两个模态的样本，平局按首个索引计算。KL 是参考效用到融合权重的散度。','']
table(['条件','O MAE','熵差 MAE','正常冲突 MAE','效用首选一致率','KL'],[[c]+[f"{macro('full',c,k):.4f}" for k in ['mae_o','mae_dh','mae_c','top','rua']] for c in conditions])
for c in conditions:
    lines+=['## '+c+' 准确率','']
    table(['方法']+names,[[m]+[fmt(values(d,m,c)) for d in SETS] for m in methods])
(ROOT/'RESULTS.md').write_text('\n'.join(lines),encoding='utf8')
print('\n'.join(lines[:53]))
