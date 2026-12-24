# A → C 一次性交接：E1 参考增强

**交接范围**：仅 E1 的固定配置、训练记录、完整评价与图表索引，供 C 在报告中作 E1-E2 整体结构对比与四格消融的训练增强基准；C 不重跑 E1，四格消融无需等待本交接。

## 版本与来源

- 基线基础包：`lab3-b-baseline`（提交 `c9daad9`），E0 冻结配置与代码由 B 提供。
- 数据：Beans 官方划分，按 B 的 `lab3/experiments/E0/seed-42/data_manifest.csv` 校验（1,295 张有效 500×500 RGB，class_to_idx = `{angular_leaf_spot: 0, bean_rust: 1, healthy: 2}`）。
- 成员 A 实现：`lab3/plant_disease_cnn_assignment/tasks/augmentation/`。
- 正式结果目录：`lab3/experiments/E1/seed-42/`。

## 固定条件（与 E0 完全相同，仅训练变换改变）

- 网络：SimpleCNN（2,121,251 参数），不加载 E0 权重，从头训练。
- 训练：batch 32、Adam、CrossEntropyLoss、lr 0.001、weight_decay 0、10 轮、seed 42、最低验证 loss 选轮（并列取早轮）、无早停/调度/采样。
- 归一化：`mean=(0.485, 0.456, 0.406)`、`std=(0.229, 0.224, 0.225)`；评估变换 `Resize((128,128)) + ToTensor + Normalize`。
- 训练增强（E1）：`Resize((144,144))` → `RandomResizedCrop(128, scale=(0.8,1.0))` → `RandomHorizontalFlip(0.5)` → `ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2)` → `ToTensor` → `Normalize`；与 B `transforms.train_tf_aug` 一致。

## E1 正式结果（已完成，seed 42）

| 项目 | 数值或路径 |
| --- | --- |
| 选中轮次 / 验证准确率 | 第 7 轮（最低验证 loss 0.480375），验证 Accuracy 0.7669（102/133） |
| 测试 Accuracy | 0.8125（104/128，与 E0 持平） |
| Macro-Precision / Macro-Recall / Macro-F1 | 0.8155 / 0.8130 / 0.8138 |
| 逐类召回 | angular_leaf_spot 0.7674；bean_rust 0.7907；healthy 0.8810 |
| 原始混淆矩阵 | `[[33,8,2],[7,34,2],[1,4,37]]`（行真实、列预测，顺序同 class_to_idx） |
| 参数量 / 训练耗时 | 2,121,251 / 133.81 s（Intel Core i7-14650HX，CPU） |

全部材料均在 `lab3/experiments/E1/seed-42/`：`config.json`、`history.csv`、`run.json`、`validation_predictions.csv`、`checkpoint.md`、`metrics.json`、`predictions.csv`、`confusion_matrix.csv`、`summary.csv`、`analysis.md`、`figures/`（含 `history.png`、`confusion_matrix.png`、`examples-correct.png`、`examples-wrong.png`、`augmentation-preview.png`）。检查点 SHA-256 与恢复方法见 `checkpoint.md`；权重通过附件/链接交付，不提交 Git。

## 已知限制

- E1 与 E0 的训练平台可能不同，训练耗时只反映本机 CPU 实测，不作算法速度倍数比较；网络结构相同，参数量可直接比较。
- 单种子（42）观察，不宣称统计显著；E1-E2 同时改变网络结构与通道/池化，不能单独证明 BN/Dropout 的贡献。

## 验收建议

C 接收时只需核对 `config.json` 的增强与公共设置、`summary.csv` 与 `metrics.json` 一致、图表可读，并按需加载 E1 检查点做一小批推理确认；不需要重跑 E1。
