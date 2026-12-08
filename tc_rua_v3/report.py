from run import SETS,MODES,ROOT,json,np
from itertools import product
methods=MODES+['gate','qmf']
seeds=[42,43,44]
conds='clean noise20 noise50 noise90 missing all90'.split()
def read(folder,d,m,s):
    return json.loads((ROOT/folder/f'{d}-{m}-{s}.json').read_text())
data={(d,m,s):read('results',d,m,s) for d,m,s in product(SETS,methods,seeds)}
diag={(d,m,s):read('diagnostics',d,m,s) for d,m,s in product(SETS,['full','swap'],seeds)}
for row in data.values():
    assert set(row)==set(conds)
    for r in row.values():
        assert all(0<=r[k]<=1 for k in ['acc','f1','ece']) and np.isfinite(r['nll'])
def arr(m,k='acc',c='clean'):
    return np.array([[data[d,m,s][c][k] for s in seeds] for d in SETS])
lines=['# TC-RUA-RIB v3 五数据集验证','300 次主训练 × 6 种测试条件。另用相同种子复训 30 次做错配和混合噪声诊断。各数据集等权。ACC、宏 F1、ECE 以百分数表示，差值为百分点。NLL 和 ECE 越低越好。']
def table(title,cols,rows):
    lines.extend(['','## '+title,'','|'+'|'.join(cols)+'|','|'+'---|'*len(cols)])
    for row in rows:
        lines.append('|'+'|'.join(v if isinstance(v,str) else f'{v:.4f}' for v in row)+'|')
table('各场景准确率与干净集指标',['方法']+conds+['宏 F1','NLL','ECE'],[[m]+[100*arr(m,'acc',c).mean() for c in conds]+[100*arr(m,'f1').mean(),arr(m,'nll').mean(),100*arr(m,'ece').mean()] for m in methods])
for c in conds:
    table(c+' 准确率，三种子均值 ± 样本标准差',['方法']+SETS,[[m]+[f'{v.mean():.2f} ± {v.std(ddof=1):.2f}' for v in 100*arr(m,'acc',c)] for m in methods])
rows=[]
for m in methods[1:]:
    v=100*(arr('full')-arr(m))
    rows.append([m,*v.mean(1),v.mean(),f'{(v>0).sum()}/{(v==0).sum()}/{(v<0).sum()}'])
table('干净集配对差值，full 减对照',['对照']+SETS+['均差','胜/平/负'],rows)
table('重训诊断，混合等级与异类换配',['数据','方法','O ACC %','O Spearman','C AUROC','C 损失改善','换配 ACC %'],[[d,m]+[np.mean([diag[d,m,s][k] for s in seeds])*(100 if k.endswith('acc') else 1) for k in ['o_acc','rho','auc','c_gain','mismatch_acc']] for d,m in product(SETS,['full','swap'])])
rows=[]
for m in ['full','swap']:
    for key in 'OAC':
        x=[data[d,m,s]['clean'][key] for d,s in product(SETS,seeds)]
        rows.append([m,key,np.mean([a[0] for a in x]),np.mean([a[1] for a in x]),np.mean([a[2] for a in x])])
table('干净集后验诊断',['模型','任务','每维 KL','均值方差','平均后验标准差'],rows)
table('干净集效用与风险',['方法','O 干净','O 全噪','A 损失改善','效用 KL','打乱后 KL','打乱后 ACC %','权重极差'],[[m,arr(m,'ro').mean(),arr(m,'ro','all90').mean(),*[arr(m,k).mean() for k in ['a_gain','rua','shuffle_rua']],100*arr(m,'shuffle_acc').mean(),arr(m,'spread').mean()] for m in ['full','swap']])
lines+=['','每个数据集的三个种子共享测试样本，胜负统计仅作描述。C 的错配诊断把真正异类的模态对与原始配对比较。A/C 改善是固定基准减模型的归一化 BCE，负值表示变差。缺失后不足两个有效模态时不解释配对指标。']
(ROOT/'RESULTS.md').write_text('\n'.join(lines),encoding='utf8')
print(len(data),len(diag))

