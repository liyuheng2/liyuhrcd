"""Validate the complete run matrix and generate aggregate and paired tables."""
from pathlib import Path
import csv
import itertools
import json
import numpy as np
from run import SETS, MODES, SEEDS, CONDITIONS

ROOT=Path(__file__).resolve().parent
METRICS=['acc','f1','nll','ece','brier','aurc']


def write_csv(name,rows):
    keys=list(dict.fromkeys(key for row in rows for key in row))
    with (ROOT/name).open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def report():
    data={}
    detailed=[]
    for ds,method,seed in itertools.product(SETS,MODES,SEEDS):
        rec=json.loads((ROOT/'results'/f'{ds}-{method}-{seed}.json').read_text())
        assert (rec['dataset'],rec['method'],rec['seed'])==(ds,method,seed)
        assert set(rec['metrics'])==set(CONDITIONS)
        for condition,s in rec['metrics'].items():
            assert all(np.isfinite(v) for v in s.values()) and all(k in s for k in METRICS)
            data[ds,method,seed,condition]=s
            detailed.append(dict(dataset=ds,method=method,seed=seed,condition=condition,
                                 train_seconds=rec['seconds'],parameters=rec['parameters'],**s))
    write_csv('runs.csv',detailed)
    summary=[]
    paired=[]
    def matrix(method,condition,key):
        return np.array([[data[ds,method,seed,condition][key] for seed in SEEDS] for ds in SETS])
    for method,condition in itertools.product(MODES,CONDITIONS):
        means={}
        for key in METRICS:
            values=matrix(method,condition,key)
            means[key]=values.mean()
            means[key+'_sd']=values.mean(0).std(ddof=1)
            if method!='full':
                diff=matrix('full',condition,key)-values
                ds_diff=diff.mean(1)
                null=np.array([np.mean(ds_diff*sign) for sign in itertools.product([-1,1],repeat=len(SETS))])
                paired.append(dict(method=method,condition=condition,metric=key,full_minus_method=diff.mean(),
                                   positive_datasets=int((ds_diff>0).sum()),
                                   sign_flip_p=float(np.mean(np.abs(null)>=abs(ds_diff.mean())-1e-12))))
        summary.append(dict(dataset='mean',method=method,condition=condition,**means))
        for index,ds in enumerate(SETS):
            row=dict(dataset=ds,method=method,condition=condition)
            for key in METRICS:
                vals=matrix(method,condition,key)[index]
                row[key],row[key+'_sd']=vals.mean(),vals.std(ddof=1)
            summary.append(row)
    write_csv('summary.csv',summary)
    write_csv('paired.csv',paired)
    def table(headers,rows):
        return '\n'.join(['| '+' | '.join(headers)+' |','|'+'---|'*len(headers)]+
                         ['| '+' | '.join(map(str,row))+' |' for row in rows])
    def pct(m,c,k):
        return '%.2f'%(matrix(m,c,k).mean()*100)
    out=['# TC-RUA-RGIB 五数据集实测','五套数据等权，三种子。ACC、宏 F1 以百分数计。各项为本地特征级实测。完整模型的核心对照为 fixed、fixed_cond、no_condition、shuffle 和 no_ib。','## 完整模型及对照',
         table(['方法','干净 ACC','干净宏 F1','噪声 0.9 宏 F1','跨类换配宏 F1','缺一模态宏 F1','干净 NLL','干净 ECE'],[
            [m,pct(m,'clean','acc'),pct(m,'clean','f1'),pct(m,'noise90','f1'),pct(m,'cross','f1'),pct(m,'missing','f1'),
             '%.3f'%matrix(m,'clean','nll').mean(),'%.3f'%matrix(m,'clean','ece').mean()] for m in MODES]),
         '## 逐数据集的干净宏 F1','均值 ± 三种子样本标准差，单位为百分点。',
         table(['数据集','Full','Fixed IB','Fixed conditional','No IB','v2','早期拼接','PDF','TMC','TMC+过滤'],[
            [ds]+['%.2f ± %.2f'%(100*matrix(m,'clean','f1')[i].mean(),100*matrix(m,'clean','f1')[i].std(ddof=1))
                  for m in ['full','fixed','fixed_cond','no_ib','v2','early','pdf','tmc','filtered_tmc']] for i,ds in enumerate(SETS)]),
         '## 机制诊断','在 0.9 单模态噪声下，O、A 对准冻结教师给出的目标，效用符号以当前学生移除模态后的正确类概率变化为准。正效用比例可用于判断始终预测正号能达到的准确率。相关系数只在目标与预测均有变异时定义。',
         table(['数据集','O Spearman','A Spearman','效用符号准确率','正效用比例','平均基础 KL'],[
             [ds]+['%.3f'%np.mean([data[ds,'full',seed,'noise90'].get(k,np.nan) for seed in SEEDS])
                   for k in ['o_rho','a_rho','u_sign','u_positive','kl']] for ds in SETS]),
         '## 配对比较','paired.csv 按相同数据集、种子及测试扰动相减，先在每套数据内平均三种子，再以五个数据集为单位做双侧精确符号翻转。最小双侧 p 值为 0.0625。多项对照未作多重校正。种子标准差仅反映本划分内的运行波动。']
    probes=ROOT/'probes.csv'
    if probes.exists():
        with probes.open() as f:
            rows=list(csv.DictReader(f))
        assert len(rows)==120
        rows_out=[]
        for m,layer in itertools.product(['full','fixed','fixed_cond','no_ib'],['semantic','posterior_mean']):
            group=[r for r in rows if r['method']==m and r['layer']==layer]
            rows_out.append([m,layer]+['%.3f'%np.mean([float(v[k]) for v in group])
                                       for k in ['clean_acc','noisy_acc','noise_acc','relative_drift']])
        out+=['## 冻结表示线性探针','同一干净训练样本和加噪版本成对训练污染探针，污染检测机会水平为 0.5。分类探针仅在干净训练表示上拟合。每一有效模态独立计样本，表中五套数据等权。漂移为配对表示均方距离相对于干净表示散布的平方根。',table(['模型','层','干净类别 ACC','加噪类别 ACC','污染检测 ACC','相对漂移'],rows_out)]
    (ROOT/'RESULTS.md').write_text('\n\n'.join(out)+'\n',encoding='utf-8')
    print(f'{len(data)} test evaluations verified.',flush=True)


if __name__=='__main__':
    report()

