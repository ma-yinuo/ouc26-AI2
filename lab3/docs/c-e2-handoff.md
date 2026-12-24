# C → D 交接 · E2 ImprovedCNN · seed 42 · epoch 06

**D 做一次加载/推理确认后即可独立开始 T1/S1，不重跑 E2。** E2 已训练和评价完毕，是四格中的 BN 开、Dropout=0.3 组，也是 T1/S1 的共同冻结对照。

| 需要做的事 | 入口 |
| --- | --- |
| 查看 E2 结果与图表 | [E2 材料目录](../experiments/E2/seed-42/) |
| 取得权重并核对 SHA-256 | [E2 检查点说明](../experiments/E2/seed-42/checkpoint.md) |
| 看模型开关和四组配置 | [ImprovedCNN](../plant_disease_cnn_assignment/models/improved_cnn.py)、[configs.py](../plant_disease_cnn_assignment/tasks/model_ablation/configs.py) |
| 看 E2 类别误差和泛化分析 | [E2 分析](../experiments/E2/seed-42/analysis.md) |

## 1. 版本与来源

- 训练版本为 `1d0757099e25d5bba60891aa81d9c1cc07e00aa1`，四个原始附件均记录 `project_dirty=false`。运行记录与 summary 使用这一版本。交付分支为 `lab3-c-model-ablation`；交付版更新了重跑目录分配和复核入口。
- 基线基础包：B 的 `c9daad9`（[基线交接说明](baseline-handoff.md)）。
- E1 参考结果：A 的分支提交 `1646ef7`，路径 `lab3/experiments/E1/seed-42/`；E1 只用于报告对照，不参与 T1/S1 训练。
- 数据：Beans 官方划分，训练/验证/测试 1,034/133/128；映射角斑病 0、豆锈病 1、健康 2；与 B 的 `data_manifest.csv` 逐文件摘要一致。E1、E2、四格和 T1/S1 都使用同一数据和参考增强。

## 2. E2 的构造与权重

E2 为 ImprovedCNN：三组卷积 32/64/128，前两次卷积后接 BN、ReLU、2×2 最大池化，第三次卷积后接 BN、ReLU、全局平均池化；分类头为 Flatten、Dropout(0.3)、128→3 线性层。BN 开、Dropout=0.3，参数量 94,083；卷积偏置保留。D 使用附件 **C-to-D-E2-seed42.zip**。外层交接包含 E2 完整实验目录、原始权重 ZIP、模型、推理与训练代码；Beans 使用 B 已交接的官方划分。

### 从解压到验收

在 PowerShell 中切换到附件所在目录，激活已有的项目 Python 环境，然后执行以下命令。将最后一行的数据路径替换成 B 的 Beans 根目录，里面应有 `train`、`val`、`test`。解压目的地选一个新的目录。

```powershell
Expand-Archive -LiteralPath ./C-to-D-E2-seed42.zip -DestinationPath ./C-to-D-E2
Set-Location ./C-to-D-E2/lab3/plant_disease_cnn_assignment
python -m tasks.model_ablation.verify --experiment E2 --data-dir "D:/path/to/beans"
```

若数据已放入当前工程的 `datasets/beans`，直接运行 `python -m tasks.model_ablation.verify --experiment E2`。脚本自动读取外层包随附的原始权重 ZIP，核对运行记录和权重摘要，复算 133 条验证、128 条测试预测，再核对混淆矩阵和汇总指标。预期末行如下。

```text
PASS E2  epoch=6  val=133  test=128  accuracy=74.22%  macro-F1=73.68%
```

### 在 D 的代码中加载模型

在上述工程目录运行以下 PowerShell 命令可得到单独的 `best.pt`。原始权重 ZIP 与解压后的权重摘要见[检查点说明](../experiments/E2/seed-42/checkpoint.md)。

```powershell
Expand-Archive -LiteralPath ../.local/checkpoints/E2-ImprovedCNN-seed42-epoch06.zip -DestinationPath ./outputs/C-shared/E2
```

```python
import torch
from tasks.model_ablation.run import load_experiment_checkpoint

model, state = load_experiment_checkpoint("outputs/C-shared/E2/best.pt", torch.device("cpu"))
classes = sorted(state["class_to_idx"], key=state["class_to_idx"].get)
```

`load_experiment_checkpoint` 按存档配置重建模型、载入权重并进入评估模式。也可在复核命令后加 `--checkpoint outputs/C-shared/E2/best.pt` 指定这份文件。

## 3. E2 的冻结结果

- 选中第 6 轮（最低验证损失 0.584789，并列取更早轮）；验证集判对 102/133（76.69%）。
- 测试集判对 95/128（74.22%）；Macro-Precision 73.74%、Macro-Recall 74.33%、Macro-F1 73.68%；测试交叉熵 0.5665。
- 训练+逐轮验证 89.86 秒（Intel Core i9-14900HX，CPU，8 线程）；计时不含初始化、写盘、重载、测试和绘图。
- 逐类测试召回：角斑病 34/43（79.07%）、豆锈病 24/43（55.81%）、健康 37/42（88.10%）。
- 测试混淆矩阵（行真实、列预测）：`[[34, 7, 2], [10, 24, 9], [1, 4, 37]]`。

E2 的完整材料：`config.json`、`history.csv`、`run.json`、`validation_predictions.csv`、`checkpoint.md`、`metrics.json`、`predictions.csv`、`confusion_matrix.csv`、`summary.csv`、`model_layers.csv`、`analysis.md`、`figures/`。


## 4. 给 D 的验证诊断（S1 目标类别）

D 的 S1 必须按**验证预测**选择召回最低的病害类别，不能使用测试成绩。E2 的 [validation_predictions.csv](../experiments/E2/seed-42/validation_predictions.csv) 共 133 条，按真实/预测标签统计：

| 真实类别 | 验证样本数 | 验证正确数 | 验证召回 | 是否病害 |
| --- | ---: | ---: | ---: | --- |
| 角斑病（class 0） | 44 | 28 | 63.64% | 是 |
| 豆锈病（class 1） | 45 | 36 | 80.00% | 是 |
| 健康（class 2） | 44 | 38 | 86.36% | 否 |

验证混淆矩阵为 `[[28, 13, 3], [4, 36, 5], [3, 3, 38]]`。两种病害中角斑病召回最低，因此按本组约定 **S1 的目标类别为角斑病（类别编号 0）**；若后续 D 的另一实现给出不同统计，以同一份验证预测按“召回最低的病害类别，并列取编号较小者”复算为准。S1 规定目标类每样本权重 1.5、其余 1.0，有放回采样，每轮长度等于原训练集，关闭 shuffle，保存实际采样频数；验证/测试不采样，不叠加类别加权损失。T1 只增加 StepLR（每 5 轮乘 0.5），仍以 E2 为对照；两组都不修改 E2 的模型、增强和训练基础设置。

注意：E2 的**测试**集召回最低的是豆锈病（55.81%），与验证集最低的角斑病不一致。这是单种子、单次划分下类别级诊断对样本组成敏感的表现；按实验纪律，S1 目标仍取验证诊断的角斑病，测试结果不用于反向选类或调参。这个不一致也应在 D 的分析中作为局限说明。

## 5. 已知限制与使用纪律

- E2 单种子（42），测试集 128 张；1 张图片即影响 0.78 个百分点，不能把类别或总体差异写成统计显著。
- E2 的测试准确率低于 E1（81.25%）和 E0（81.25%）；它的价值是作为冻结改进模型/四格双开组和计算代价更小的对照，不代表它优于 SimpleCNN。T1/S1 只能报告相对 E2 的变化，不能把 E2 当成本组最佳模型。
- E2 在 10 轮预算内训练准确率仍偏低，C10 的验证损失到第 10 轮仍在下降；T1 的调度和 S1 的采样都应保持与 E2 可比的其他条件，不擅自改变轮数、增强或正则化。
- E2 的权重不复用优化器状态；按基线交接约定，T1/S1 使用 E2 的冻结模型结构和训练配置**从头训练**，不加载 E2 权重，E2 权重只用于对照、复核和交接验证。D 不能覆盖或重写 C 的 `lab3/experiments/E2/` 和 `models/improved_cnn.py`，应在自己的 `tasks/training_sampling/` 中适配。
