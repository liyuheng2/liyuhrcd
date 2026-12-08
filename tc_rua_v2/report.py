"""Aggregate complete paired runs only. No test-set model selection."""
import json, math, statistics as st
from run import ROOT, SETS, MODES, BASE
methods=MODES+['gate','qmf']
baselines=BASE+['gate','qmf']
seeds=[42,43,44]
conditions=['clean','noise20','noise50','noise90','missing','all90']
data={}
for d in SETS:
    for a in methods:
        for s in seeds:
            row=json.loads((ROOT/'results'/f'{d}-{a}-{s}.json').read_text())
            assert set(row)==set(conditions)
            assert all(math.isfinite(v) for metrics in row.values() for v in metrics.values())
            data[f'{d}-{a}-{s}']=row
(ROOT/'metrics.json').write_text(json.dumps(data,separators=(',',':')))
def v(d,a,c='clean',k='acc'):
    return [data[f'{d}-{a}-{s}'][c][k] for s in seeds]
def mean(a,c='clean',k='acc'):
    return st.mean(st.mean(v(d,a,c,k)) for d in SETS)
lines=['# TC-RUA-RIB v2 实测结果','',f'{len(data)} 次训练，每次 6 个测试条件。各数据集等权，种子 42、43、44。准确率与宏 F1 用百分数，差值用百分点。','']
def table(headers, rows):
    lines.extend(['|'+'|'.join(headers)+'|','|'+'|'.join(['---']*len(headers))+'|'])
    lines.extend('|'+'|'.join(row)+'|' for row in rows)
    lines.append('')
lines.append('## 干净测试集与最佳基线的比较\n')
def compare(d):
    best=max(baselines,key=lambda a:st.mean(v(d,a)))
    f=st.mean(v(d,'full'))
    b=st.mean(v(d,best))
    return [d,f'{100*f:.2f}',best,f'{100*b:.2f}',f'{100*(f-b):+.2f}',f'{100*st.mean(v(d,"uniform")):.2f}']
table(['数据集','v2','最高基线','基线准确率','差值','均匀融合'],map(compare,SETS))
lines.append('最高基线按各数据集测试均值事后列出，仅供描述。下表各列独立比较同一种方法。\n')
for k in ['acc','f1','ece','nll']:
    lines.append('## '+k+'\n')
    scale=100 if k in ['acc','f1'] else 1
    table(['方法']+conditions,([a]+[f'{scale*mean(a,c,k):.4f}' for c in conditions] for a in methods))
lines.append('## 相同种子配对差值（完整模型减对照）\n')
def diff(a):
    z=[100*(x-y) for d in SETS for x,y in zip(v(d,'full'),v(d,a))]
    return [a,f'{st.mean(z):+.3f}',str(sum(i>0 for i in z)),str(z.count(0)),str(sum(i<0 for i in z))]+[f'{100*(mean("full",c)-mean(a,c)):+.3f}' for c in ['missing','all90']]
table(['对照','干净差值','胜','平','负','缺失差值','全噪声差值'],(diff(a) for a in methods if a!='full'))
lines.append('## 机制诊断（完整模型）\n')
keys=['mae_o','mae_dh','mae_c','top','rua']
table(['条件']+keys,([c]+[f'{mean("full",c,k):.5f}' for k in keys] for c in conditions))
for c in conditions:
    lines.append('## '+c+' 准确率均值 ± 种子样本标准差\n')
    table(['方法']+SETS,([a]+[f'{100*st.mean(v(d,a,c)):.2f} ± {100*st.stdev(v(d,a,c)):.2f}' for d in SETS] for a in methods))
(ROOT/'RESULTS.md').write_text('\n'.join(lines),encoding='utf8')
print(len(data),'runs verified')
