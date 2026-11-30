# RUA-RIB 固定协议验证

## 数据

| 数据集 | 模态 | 类别 | 训练 / 验证 / 测试 |
|---|---|---:|---:|
| CMU-MOSI | 文本、音频、视觉 | 3 | 1284 / 229 / 686 |
| CH-SIMS | 文本、音频、视觉 | 3 | 1121 / 718 / 442 |
| MELD-small | 文本、音频 | 7 | 9962 / 1136 / 2610 |
| IEMOCAP | 文本、音频、视觉 | 6 | 4946 / 864 / 1623 |
| PAD-UFES-20 | 图像、临床变量 | 6 | 1344 / 475 / 479 |
| UCI HAR | 加速度计、陀螺仪 | 6 | 5963 / 1389 / 2947 |

CMU-MOSI 和 CH-SIMS 缓存均使用负、零、正三分类。CH-SIMS 用源视频互斥的自定义划分，附件中的五分类需要另一套标签协议。PAD-UFES-20 按患者分组，UCI HAR 按参与者分组。特征加载器检查样本与组在划分间互斥，并仅用训练集拟合标准化。测试结论适用于这些固定划分和特征层扰动。MELD-small 由发布版对话特征构成。

## 训练

使用种子 11、22、33，固定 AdamW（学习率 0.001、weight decay 0.0001）、批大小 128、宽度 128、瓶颈维数 16、分类预热 5 轮、风险预热 5 轮、联合训练 30 轮。新算法的压缩与 RUA 系数均为 1。原版 EC-RIB v2 保留训练协议的 β=0.001 和 LogMeanExp，所有方法使用同样的训练增强分布与最终一轮模型。没有参数搜索、早停或测试标签驱动的训练选择。验证划分保留，报告原始预测的校准指标。基线只执行分类预热与联合训练。CUDA Graph 用于减少 Python 调度开销。

训练使用随机模态缺失和观测模态上的高斯噪声。高斯强度由 0、0.2、0.5、0.9 等概率抽取。训练时每个已有模态独立以 15% 概率遮蔽，始终保留至少一个模态。测试含干净特征、四档高斯噪声、训练未使用的坐标丢弃、四档随机缺失、指定模态受污染或缺失、单模态以及同类或跨类换配。换配只用于测试。随训练更新的干净参考走同一分类器、使用停止梯度，效用由移除一个当前可用模态前后的标签 NLL 之差计算。缺失模态的融合权重为零，单模态权重为一。

## 比较方法

- Late、Concat、Gate 分别提供等权决策融合、特征拼接与可学习门控对照。
- TMC / ETMC 检查自适应证据融合，扩展版加入联合伪视图。 [TMC 原论文](https://arxiv.org/abs/2102.02051) · [扩展版论文](https://arxiv.org/abs/2204.11423)
- QMF 检查基于置信度的低质量模态动态融合。 [ICML 2023](https://proceedings.mlr.press/v202/zhang23ar.html)
- MMDynamics 检查特征与模态层面的动态门控。 [CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Han_Multimodal_Dynamics_Dynamical_Fusion_for_Trustworthy_Multimodal_Classification_CVPR_2022_paper.html)

上述论文基线使用仓库中的共享输入适配实现，在相同缓存特征与可用性掩码上重新训练。原 EC-RIB v2 也在这个训练划分上重新训练。判断 RUA 的单独贡献时使用完整模型与 ec_rib_csf 的配对对照，二者共用证据加权损失与风险融合。原 v2 的比较还包含损失聚合、系数与梯度路径的变化。

| 运行名 | 对应设计 |
|---|---|
| ec_rib_v2 | A0，原模型 |
| fixed_ib_uniform | A1，固定 IB 与均匀融合 |
| ec_rib_csf | A2，合并 IB 与 CSF |
| no_ib_rua | A3，保留证据加权风险回归与确定性风险编码，去除抽样和 KL |
| fixed_ib_rua | A4，压缩与保留权重恒为 1 |
| rua_rib | A5，完整模型 |
| shuffled_evidence_rua | A6，在同风险任务的有效实例内打乱证据幅度 |
| shuffled_utility_rua | A7，在相同可用模态组合内打乱效用分布 |
| no_detach_rua | A8，联合阶段开放分类与风险通路的梯度；参考目标依旧停止梯度 |
| safe_fusion_rua | A9，将风险权重与均匀权重各取一半，并对实际融合分布计算 RUA |

## 运行和读表

在 PyCharm 打开项目根目录，然后选择 **RUA-RIB validation (CUDA)**。使用已有特征时，将对应数据集的 train.npz、val.npz、test.npz 放在 data/features 下，或者在命令行指定 --data。缓存文件需要 ids、groups、mask、y 和依模态顺序编号的 x0、x1、x2；双模态只需 x0、x1。

```powershell
python validate_rua_rib.py --device cuda
python validate_rua_rib.py --device cpu
python validate_rua_rib.py --smoke
```

默认正式目录是 runs/rua_rib。不同环境、代码版本或特征缓存可用 --out 指定独立目录。同一设置重复运行会读取已完成的单元并继续。--eager 用于无法使用 CUDA Graph 的环境。正式矩阵为 6 个数据集 × 17 个方法 × 3 个种子。COMPLETE.json 是完整矩阵完成标记。

- per_seed.csv 包含分类、校准、错误检测、风险回归、冲突及效用诊断的逐种子数据。summary.csv 给出均值及种子标准差。
- 配对表的差值方向是 RUA-RIB 减对照。按数据集的表配对相同种子，跨数据集的表先取种子均值，再对数据集等权。t 区间和双侧符号翻转为探索性统计，未校正多重比较。三种子的双侧符号翻转最小 p 值为 0.25。
- utility_order 对同一样本内的有效模态对计算排序正确率，平权记半分。utility_spearman 汇总多模态样本的有效模态条目。useful_underweighted 为正效用模态中权重低于均匀权重的比例。参考效用统一由同数据集、同种子的干净训练预热分类器离线计算。
- O、A、C 的 MAE / RMSE 目标分别为污染强度、相对当前模型干净预测的熵变化、按干净预测置信度修正的正常冲突。A 的 MAE 衡量熵变化预测，C 的 MAE 衡量正常冲突预测。换配 AUROC / AUPRC 区分已换配目标的跨类与同类换配。
- training.csv 记录参数量、实测训练时间、干净批推理延迟及最终训练 KL 与 RUA。不同模型的原生可信分数用于 error_auroc 和 aurc，共同比较可参考 maxprob_error_auroc 与 maxprob_aurc。风险代理分数与变分 KL 都按实现名称报告。

数据准备使用 fetch_small.py、prepare_small.py 以及 fetch_cross_domain.py、prepare_cross_domain.py。额外下载依赖包括 certifi 和 requests，PAD-UFES-20 Parquet 转换需要 pyarrow。现有缓存可直接运行。
