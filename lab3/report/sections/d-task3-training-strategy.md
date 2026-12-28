# 成员 D：Task 3 训练策略与易混类别优化

## 1. 问题背景与目标

Beans 数据集包含三类叶片图像：`angular_leaf_spot`（角斑病）、`bean_rust`（豆锈病）和 `healthy`（健康）。官方划分为训练集 1034 张、验证集 133 张、测试集 128 张，三类样本接近均衡。

成员 C 的 E2 模型（ImprovedCNN + BatchNorm + Dropout 0.3）测试集 Accuracy 为 74.22%，Macro-F1 为 73.68%。但逐类指标显示明显短板：

- `bean_rust` Recall 仅 0.558；
- `angular_leaf_spot` Recall 0.791；
- `healthy` Recall 0.881。

验证集诊断指向 `bean_rust` 易与 `angular_leaf_spot` 混淆。因此 D 的优化目标确定为：在不改变 E2 网络结构和参数量的前提下，通过训练策略与采样策略改善易混类别识别，重点提升 `bean_rust` 的召回率，同时观察对整体 Accuracy、Macro-F1 及其他类别的副作用。

## 2. 优化方向与实验设计

D 负责两个方向：

- **T1 训练调度**：在 E2 基础上加入 `ReduceLROnPlateau` 和早停，改善后期收敛与易混类别学习。
- **S1 采样策略**：在 E2 基础上加入 `WeightedRandomSampler`，观察采样策略对类别识别的影响。

### 2.1 统一基座

两组实验均保持与 C 的 E2 完全一致的模型与训练设置：

- 模型：ImprovedCNN（3→32→64→128，BN，Dropout 0.3，AdaptiveAvgPool）
- 输入：128×128 RGB
- 增强：reference 增强
- 优化器：Adam，学习率 0.001
- 轮次：10
- Batch size：32
- 随机种子：42
- 参数量：94,083
- 模型选择：按验证损失最低选择权重
- 测试集：仅在最终评估使用一次

### 2.2 T1 训练调度

在 E2 基础上增加：

- `ReduceLROnPlateau`：mode=`min`，factor=0.5，patience=2，min_lr=1e-5，监控验证损失；
- 早停：`early_stopping_patience=4`，若验证损失连续 4 轮未改善则提前结束。

### 2.3 S1 采样策略

在 E2 基础上增加：

- `WeightedRandomSampler`：按训练集类别频数倒数计算样本权重，`replacement=True`，`num_samples=len(train_dataset)`；
- 使用自定义 sampler 时关闭 `shuffle`。

需要说明：训练集三类数量为 345 / 348 / 341，接近均衡，因此频数倒数权重近似相等。S1 的预期收益有限，其实验价值在于观察均衡数据下采样随机性对结果和类别 trade-off 的影响。

## 3. 实验结果

### 3.1 总体指标

| 实验 | 选中轮 | Val Acc | Test Acc | Macro-P | Macro-R | Macro-F1 | 参数量 | 训练时间 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E2（C） | 6 | — | 74.22% | 73.74% | 74.32% | 73.68% | 94,083 | — |
| T1 | 10 | 77.44% | 76.56% | 76.71% | 76.63% | 76.65% | 94,083 | 236.4s |
| S1 | 9 | 77.44% | 77.34% | 77.61% | 77.39% | 77.47% | 94,083 | 213.8s |

与 E2 相比：

- T1：Test Accuracy +2.34 个百分点，Macro-F1 +2.97 个百分点；
- S1：Test Accuracy +3.12 个百分点，Macro-F1 +3.79 个百分点。

两组均未增加参数量。

### 3.2 逐类 Recall

| 类别 | E2 | T1 | S1 |
|---|---:|---:|---:|
| angular_leaf_spot | 0.791 | 0.767 | 0.791 |
| bean_rust | 0.558 | 0.674 | 0.698 |
| healthy | 0.881 | 0.857 | 0.833 |

`bean_rust` Recall 提升最明显：

- T1 从 0.558 提升到 0.674（+11.6 个百分点）；
- S1 提升到 0.698（+14.0 个百分点）。

这对应 E2 中 `bean_rust` 被大量误判为 `angular_leaf_spot` 的问题得到缓解。同时出现 trade-off：T1 中 `angular_leaf_spot` 与 `healthy` Recall 略降；S1 中 `healthy` Recall 降至 0.833，`angular_leaf_spot` Precision 降至 0.756。

### 3.3 混淆矩阵

T1（真实为行，预测为列）：

```text
true\pred      angular  rust  healthy
angular          33      9      1
rust              8     29      6
healthy           0      6     36
```

S1：

```text
true\pred      angular  rust  healthy
angular          34      8      1
rust              9     30      4
healthy           2      5     35
```

主要混淆仍集中在：

- `bean_rust → angular_leaf_spot`：T1 8 例，S1 9 例；
- `bean_rust → healthy`：T1 6 例，S1 4 例；
- `healthy → bean_rust`：T1 6 例，S1 5 例；
- S1 额外出现 `healthy → angular_leaf_spot` 2 例。

## 4. 优化收益与副作用分析

### 4.1 T1 调度

收益：

- 验证集 Accuracy 达到 77.44%，测试集 Accuracy 76.56%、Macro-F1 76.65%，均高于 E2；
- `bean_rust` Recall 明显提升，说明调度后模型对易混类别的学习更充分；
- 最优轮次由 E2 的第 6 轮后移到第 10 轮，验证损失最低 0.5417，说明后期仍有改善空间。

副作用与限制：

- 10 轮内 `ReduceLROnPlateau` 仅触发一次降学习率（第 10 轮 1e-3→5e-4），调度器作用时间较短；
- 最优轮为最后一轮，说明 10 轮内尚未完全收敛；若增加轮次或更早调整 patience，可能获得更稳定的收益；
- 训练时间约 236.4s，长于 S1，主要因为完整训练到第 10 轮。

### 4.2 S1 采样

收益：

- 测试集 Accuracy 77.34%、Macro-F1 77.47%，为三组最高；
- `bean_rust` Recall 0.698，为三组最高；
- 由于未改变模型结构和参数量，收益来自训练样本组织方式与随机性，而非模型容量增加。

副作用与限制：

- 训练集三类 345/348/341 接近均衡，频数倒数权重近似相等，S1 的收益不能简单归因于“纠正类别不平衡”；
- 采样引入重复样本和随机波动，导致 `healthy` Recall 降至 0.833，`angular_leaf_spot` Precision 降至 0.756；
- 混淆矩阵出现 `healthy → angular_leaf_spot` 2 例，说明采样策略对类别边界有扰动。

### 4.3 易混类别分析

- `bean_rust` 与 `angular_leaf_spot` 仍是主要混淆对，病斑形态与颜色接近、叶片背景相似是主要原因；
- T1/S1 都显著减少了 E2 中 `bean_rust → angular_leaf_spot` 的错误，但尚未完全消除；
- `bean_rust ↔ healthy` 的互混仍存在，提示健康叶片与轻度锈病在纹理上可能相似；
- 错分样本图见：
  - `lab3/experiments/T1/seed-42/wrong_examples.png`
  - `lab3/experiments/S1/seed-42/wrong_examples.png`

## 5. 结论

1. T1 和 S1 均在参数量不变的前提下提升了测试集 Accuracy 和 Macro-F1，达到“改善易混类别识别”的目标。
2. 主要收益来自 `bean_rust` Recall 的提升：E2 0.558 → T1 0.674 / S1 0.698。
3. T1 更偏向训练过程的收敛稳定性，但 10 轮内调度触发较少、选中最后一轮，仍有继续训练空间。
4. S1 在接近均衡的数据上收益有限且伴随类别 trade-off，适合作为采样策略的对照与副作用分析。
5. 后续可考虑：
   - T1 + S1 组合；
   - 增加训练轮次或调整调度 patience；
   - 针对 `bean_rust` 做定向过采样或类别加权损失；
   - 结合错分图像进一步分析纹理/病斑特征。

## 6. 复现方式

在 `lab3/plant_disease_cnn_assignment` 目录下运行：

```bash
python -m tasks.training_strategy.check
python -m tasks.training_strategy.run --experiment T1
python -m tasks.training_strategy.run --experiment S1
python -m tasks.training_strategy.verify --experiment T1
python -m tasks.training_strategy.verify --experiment S1
python -m tasks.training_strategy.plot --experiment all
```

结果目录：

```text
lab3/experiments/T1/seed-42/
lab3/experiments/S1/seed-42/
```

每个目录包含配置、训练历史、测试指标、逐图预测、检查点以及训练曲线、混淆矩阵、正确/错分样本图。
