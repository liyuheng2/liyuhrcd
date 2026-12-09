import json,statistics as st
from pathlib import Path
from run import SETS,MODES,ROOT
def read(d,m,s):
    return json.loads((ROOT/'results'/f'{d}-{m}-{s}.json').read_text())
data={(d,m):[read(d,m,s) for s in (42,43,44)] for d in SETS for m in MODES}
lines=['# TU-RIB 五数据集实验','',
'运行 python run.py 后执行 python report.py。Python 3.11，依赖见 requirements.txt。RUA_DATA 指向特征根目录，MINT_DATA 可另设 MIntRec 根目录。各数据集目录需 train、val、test 三份 npz，包含 ids、mask、y、x0 至 xM-1。audit.py 检查 ID 并生成指纹，请先备份原指纹。run.py 会跳过已有结果，改动后请使用空 results 目录。','',
'本轮新训练 full 及六项消融。uniform（均匀双路径）、early（拼接）、prob、logit、entropy、tmc 和 legacy 复用上一版同指纹缓存、同训练协议的结果。tmc 采用 [TMC](https://github.com/Han-Zongbo/TMC) 的证据融合思路，使用共享骨干和固定 KL 权重，属于适配版。legacy 用留一效用、风险证据和均匀残差。','',
'risk_evidence 去掉动态压缩中的效用证据，fixed 使用等权 KL，no_rua 去掉效用监督，no_ib 同时去掉采样和 KL，no_context 去掉冲突交互，loo 仅替换监督为留一效用。','',
'固定 Adam 0.001，隐藏维 64，潜变量 16，β=γ=1，5+5+30 轮，基线分类训练 35 轮。前三套批量 256，后两套 1024。训练噪声独立等概率抽取 0、0.2、0.5、0.9，只用训练集标准化，无验证集选轮。基线跳过风险预热，因此联合阶段与完整模型的批次和噪声序列不完全相同。','',
'CH-SIMS 采用重划分，MOSI 含中性类，MIntRec 为 20 类，MELD-small 仅文本和音频，IEMOCAP 仅 Session 5 测试。ID 互斥无法保证剧集或说话人互斥。','',
'以下为种子 42、43、44 的均值，单数据集附样本标准差。总体按数据集等权。ACC、宏 F1 和 10 箱 ECE 用百分数，NLL 与 ECE 越低越好。noise 为随机单模态高斯噪声，数字表示标准差乘 100，all90 污染全部模态，missing 随机删除一个可用模态并保留至少一个。']
for d in ['总体']+SETS:
    lines+=['','## '+d]
    for c in data[SETS[0],'full'][0]:
        lines+=['','### '+c,'','|方法|ACC|宏 F1|NLL|ECE|','|---|---:|---:|---:|---:|']
        for m in MODES:
            row=[m]
            for k in ['acc','f1','nll','ece']:
                v=[r[c][k]*(1 if k=='nll' else 100) for a in (SETS if d=='总体' else [d]) for r in data[a,m]]
                row.append(f'{st.mean(v):.4f}'+('' if d=='总体' else f' ± {st.stdev(v):.4f}'))
            lines.append('|'+'|'.join(row)+'|')
(ROOT/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
print('\n'.join(lines[15:34]))
