# TC-RUA-RIB 单输出模型与配对验证

[model.py](model.py) 实现恢复效用条件信息瓶颈、风险效用分解和反事实效用对齐。单个 16 维潜变量的均值方向估计恢复效用，正交残差经一个线性输出与原始预测熵共同估计有符号损害。与[原完整版](../tc_rua_rib_recovery_ib)相比，训练时已删除熵变化校正及其回归损失，读出层大小由 2 × 16 变为 1 × 16。

## 在 PyCharm 运行

用 Python 3.12 打开本目录，设置本目录为工作目录。安装依赖，创建以 [workflow.py](workflow.py) 为入口的 Python 配置。`--check` 只使用合成数据，覆盖反事实参照、损失与梯度、缺失模态、标准化、旧权重兼容和部署折叠。保留 Python 断言，不启用 `-O`。

```bash
python -m pip install -r requirements.txt
python workflow.py --check
```

完整实验需要本地的预提取特征。在运行配置的环境变量中将 `RUA_DATA` 设为以下子目录的父路径，默认取 `data/features`。若 MIntRec 单独存放，将 `MINT_DATA` 设为包含 `mintrec` 的父目录。两个项目对比时须指向同一批文件。

| 目录 | 训练 / 验证 / 测试 | 类别数 | 各模态维度 |
|---|---:|---:|---|
| ch_sims | 1121 / 718 / 442 | 3 | 768, 33, 709 |
| cmu_mosi | 1284 / 229 / 686 | 3 | 768, 5, 20 |
| mintrec | 1334 / 445 / 445 | 20 | 256, 768, 256 |
| meld_small | 9962 / 1136 / 2610 | 7 | 600, 300 |
| iemocap | 4946 / 864 / 1623 | 6 | 100, 100, 512 |
| uci_har | 5963 / 1389 / 2947 | 6 | 318, 159 |

每个目录包含 `train.npz`、`val.npz`、`test.npz`。每个文件使用 NumPy 非对象类型，含一维唯一样本标识 `ids`、从 0 编号的整数标签 `y`、形状 N × M 的二值掩码 `mask`、形状 N × Dᵢ 的未标准化有限特征 `x0`、`x1` 等。每条样本至少一条有效模态。每个模态至少两个有效训练样本，在验证和测试划分中分别有来自至少两类的有效样本，以便异类换配。

[audit.py](audit.py) 核查划分之间的 ID 互斥性并记录 18 份文件的 SHA-256。训练只用训练集内有效观测的均值与样本标准差。中断后可按原命令继续。脚本核对已缓存权重的数据与源码指纹，更换特征、实现或运行环境时建议在新目录从头运行。数据、历史表格和模型参数均由使用者在本地准备或生成。

## 训练与对照

```bash
python workflow.py
```

- [train.py](train.py) 对六个数据集分别训练 9 个模型。种子 42–47 为主试验，48–50 用于复核。分类预热 5 轮、冻结主干预热瓶颈 5 轮、联合训练 30 轮。末轮评分，Adam 学习率 0.001，β = γ = 1，不搜索损失系数。
- [evaluate.py](evaluate.py) 将模型导出到 `deploy/` 后重新加载，对比每次预测的类别、概率、模态权重。每个模型分别在验证集、测试集测原始输入、单路噪声 0.2 / 0.5 / 0.9、全路噪声 0.9、缺失、遮挡、异类换配。标签只用于评分和挑选异类换配的供体，推理接口不接收标签。
- [ablate.py](ablate.py) 用种子 42–47 训练 180 个消融模型。[replicate.py](replicate.py) 用种子 48–50 复核 90 个模型。每批在每个数据集额外重跑一次参照，检查两条训练路径的参数。只运行主模型和部署评估时可用 `python workflow.py --skip-controls`。
- [compare.py](compare.py) 分开报告两批结果，生成 `REPORT.html`、`REPORT.md`、`summary.csv` 与 `paired.csv`。原始记录见 `scores.csv`、`controls.csv`、`replication.csv`。部署逐项检查见 `deployment.csv`、`verification.json`。

| 模式 | 相对单输出模型的改动 |
|---|---|
| nd_g | 条件先验中心从恢复效用 B 改成当前效用 G，损害目标仍为 B − G |
| nd_zero | 条件先验中心设为零，保留损害目标 |
| nd_no_damage | 同时移除损害回归损失和融合打分中的损害扣减 |
| nd_no_rua | 去掉联合训练的反事实效用对齐损失 |
| nd_no_orth | 训练与评估时直接用完整潜变量预测损害 |

各消融保留相同的参数形状与随机初始化，停用相应功能。消融中的去正交投影会改变训练过程。部署折叠则在训练完成后将同一投影合入线性权重。

## 与历史实验配对

先在同一分支运行[原完整版流程](../tc_rua_rib_recovery_ib/workflow.py)，生成原版、历史消融、v2、H33 和统一主干下复现的 TMC、PDF、CoRiM 表格。在本目录完成上面的训练后，单独运行汇总即可。也可将 `--history` 参数传给 `workflow.py` 一次完成新版训练与比较。

```bash
python compare.py --controls --replication --history ../tc_rua_rib_recovery_ib
```

可另加 `--slim` 指向含精简版 S 的 `trials.csv` 和 `features.sha256` 所在目录，或加 `--legacy` 指向旧双输出置零消融的 `scores.csv` 所在目录。若还持有旧双输出置零权重，可先独立运行 [replay.py](replay.py)，再用相同目录参数汇总。该脚本会导入可信历史项目的模型代码，需使用与旧实验一致的设备和软件环境。

```bash
python replay.py --history ../tc_rua_rib_recovery_ib --legacy ../delta_ablation
python compare.py --controls --replication --history ../tc_rua_rib_recovery_ib --legacy ../delta_ablation
```

ACC、Macro-F1、ECE、AURC 用百分数，NLL 和 Brier 用原值。以最大类别概率作为置信度，ECE 用 10 个等宽分箱。按数据集和条件等权平均，八条件含原始输入。配对表按新版减对照计算，先在数据集内平均种子差值，再枚举六个数据集的全部符号组合。双侧检验未校正多重比较。复核种子沿用原划分，无法据此确认统计等效或对新数据的泛化优势。

## 单独推理

```bash
python predict.py deploy/ch_sims-no_delta-42.pt input.npz predictions.npz
```

输入只需与训练匹配的原始特征和掩码。输出文件须尚未存在，含 `prob`、`label`、`confidence`、融合权重 `w` 和诊断量。默认使用 CPU，可加 `--device cuda`。可选 `--conflict` 仅在输出时计算恢复效用估计的负部，不参与分类。部署模型保留后验均值，省去方差坐标，并将正交投影折入损害层。
