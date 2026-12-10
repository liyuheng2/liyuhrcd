# CI-RIB v2 五数据集验证

Python 3.11，安装 requirements.txt 中的依赖（CUDA 版 PyTorch）。将 RUA_DATA 指向特征根目录，可另设 MINT_DATA 指向包含 mintrec 的根目录。每个数据集子目录需 train、val、test.npz，键为 ids、mask、y、x0 至 xM-1。按顺序运行 python audit.py、python run.py、python bridge.py、python report.py。结果按文件名断点续跑，修改代码或数据请换空结果目录。报告生成 runs.csv 和 summary.csv。mean 行先按种子等权平均五个数据集，再报告三个种子的均值和样本标准差。acc、f1 越高越好，10 箱 ECE、NLL 越低越好。

## 协议

沿用旧实验，种子 42、43、44，Adam 默认 0.001，隐藏层 64，风险维度 16，β=γ=1，批量前三套 256、后两套 1024。分类预热 5 轮、风险预热 5 轮、联合训练 30 轮。普通基线跳过风险预热，随机序列因此不同。无搜索、无验证选轮、无温度校准。训练按模态独立添加 0、0.2、0.5、0.9 标准差的高斯噪声。测试 clean、随机单模态三档噪声、随机缺一个模态、全模态 0.9。未做同类或跨类错配，不能据此判断错配鲁棒性。沿用 CH-SIMS 重划分、MOSI 三类、MIntRec 20 类、MELD-small 文本与音频、IEMOCAP Session 5 测试。ID 互斥不保证说话人或剧集互斥。

## 方法映射

E0 prior_full 和 E1 prior_fixed 复用旧版同指纹结果，bridge.py 可重训。E2 在 E1 上改用条件先验，E3 在批内循环移位先验，E4、E5、E6 分别在 E2 上增加有限步监督、有界读出、新 O/A。E7 在 E6 上改为方向性 C 并直接使用 C 潜变量，保留局部效用与无界读出。E8 full，E9 no_rua，E10 no_kl 保留采样，E11 no_ib 同时去掉采样，E12 no_c 将 C 表示及损失置零。额外 fixed、shuffle、local、unbounded 在 E8 上单独替换先验、打乱先验、恢复局部效用或取消读出边界。

early 为特征拼接，prob、logit 为概率或 logits 平均，uniform 为等权双路径，entropy 为熵加权双路径。tmc 参考 [Han 等的 TMC](https://github.com/Han-Zongbo/TMC)，共享骨干、固定证据 KL 权重，无退火，属于适配版。所有结论只适用于当前特征和划分。

