# RU-DIB v3 五数据集实验

Python 3.11，安装 requirements.txt，推荐 CUDA。将 RUA_DATA 指向特征根目录，可单独设置 MINT_DATA 指向包含 mintrec 的根目录。每个数据集子目录需要 train、val、test.npz，含 ids、mask、y 和 x0 至 xM-1。依次运行 python audit.py、python run.py、python report.py。更改数据或实现后使用空 results 目录。数据及指纹不随仓库分发。

沿用 CH-SIMS 重划分、MOSI 三分类、MIntRec 20 类、MELD-small 文本与音频、IEMOCAP Session 5 测试。按训练集有效模态标准化。样本 ID 互斥不能保证说话人互斥。种子 42、43、44，Adam 默认学习率 0.001，隐藏宽度 64，潜变量 16 维，β=γ=1。小数据批量 256，大数据 1024。分类预热 5 轮、风险与 KL 预热 5 轮、联合训练 30 轮。普通基线跳过风险预热，随机流因此有差异。无调参、验证选轮或温度校准。

F0 uniform 双路径等权，F1 fixed 原固定先验，F2 仅隔离梯度，F3 仅分离风险和效用，F4 full 两者结合。F5 no_kl 保留采样，F6 no_ib 同时移除采样，F7 no_rua 移除效用监督，F8 risk_only 和 F9 latent 分别限制读出为显式风险或潜变量（内部条件与损失保留），F10 no_context 移除冲突特征及损失，F11 stop 阻断分类到融合权重的梯度，F12 shuffle_u 批内循环移位监督。采用局部效用目标。另有 early 特征拼接、prob 概率平均、logit 平均、entropy 熵加权和 [TMC](https://github.com/Han-Zongbo/TMC) 适配版（共享骨干，证据 KL 固定，无退火）。

每个模型测试干净输入、随机单模态 0.2/0.5/0.9 标准差高斯噪声、随机缺一模态、全部模态 0.9 噪声。未测试语义错配。runs.csv 逐次记录，summary.csv 先按数据集等权平均再计算三种子的均值和样本标准差。准确率和宏 F1 越高越好，10 箱 ECE 和 NLL 越低越好。

