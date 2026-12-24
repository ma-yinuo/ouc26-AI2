# E1 实验分析（成员 A，seed 42）

## 目标与对照

- **目标**：在固定 SimpleCNN 上验证框架参考增强的泛化效果（E1-E0）。
- **对照**：E1 与 E0 仅训练增强策略不同；网络结构、官方划分、128×128、batch 32、Adam、交叉熵、10 轮、lr 0.001、weight_decay 0、seed 42、最低验证 loss 选轮与确定性评估变换全部继承 B 冻结基础包（c9daad9）。

## 变化因素与固定因素

- 训练增强：`reference`（框架参考增强（与 B transforms.train_tf_aug 一致））。随机裁剪可能去掉叶片边缘病斑；较强颜色扰动可能弱化病斑与健康组织的色差。
- 算子：Resize([144, 144])；RandomResizedCrop(128, scale=0.8~1.0)；水平翻转 0.5；不旋转；ColorJitter {"brightness": 0.2, "contrast": 0.2, "saturation": 0.2, "hue": 0.0}；不随机擦除。
- 归一化与评估：mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]；评估变换与 B 的 val_tf 完全一致。
- 参数量：2,121,251（SimpleCNN，与 E0 相同）；训练耗时：133.81 s（完整 10 轮训练与逐轮验证，不含最终测试与绘图）。

## 训练过程与结果

- 选中轮次：第 7 轮，验证 loss 0.480375，验证 Accuracy 0.7669（102/133）。
- 首轮 train/val loss 0.9230/0.7608，末轮 0.4429/0.4926；首轮 train/val acc 0.5725/0.6617，末轮 0.8114/0.8195。
- 测试集（128 张）Accuracy：0.8125（E0 0.8125，+0.0000）；Macro-Precision：0.8155（E0 0.8204，-0.0049）；Macro-Recall：0.8130（E0 0.8130，+0.0000）；Macro-F1：0.8138（E0 0.8128，+0.0010）。
- 逐类召回与 support：angular_leaf_spot 0.7674 (43)；bean_rust 0.7907 (43)；healthy 0.8810 (42)
- 病害误判为健康（真实非 healthy、预测 healthy）：4 张；原始混淆矩阵（行真实、列预测，顺序 ['angular_leaf_spot', 'bean_rust', 'healthy']）：angular_leaf_spot: 33, 8, 2；bean_rust: 7, 34, 2；healthy: 1, 4, 37。

## 图表

- 训练曲线：figures/history.png
- 混淆矩阵：figures/confusion_matrix.png
- 正确样本：figures/examples-correct.png
- 错误样本：figures/examples-wrong.png
- 增强示例（病斑保留与边缘风险）：figures/augmentation-preview.png

## 讨论与局限

- 单种子（42）观察，不宣称统计显著；增强是否带来泛化收益需同时看验证与测试以及逐类召回，不能只取测试最高点。
- 与 B 的 E0 在不同机器/CPU 上完成，训练耗时不能直接作为算法速度倍数比较；模型结构相同，参数量可直接比较。
- A1 与 E1 同时改变了缩放/裁剪、旋转与颜色扰动强度，属于整体策略对比，差异不能单独归因于某一个算子。
- 病斑保留的定性依据来自 `augmentation-preview.png`；若 A1 仍出现病害漏判为健康，应结合 `examples-wrong.png` 中的具体叶片说明是否由旋转角区、亮度对比度或病斑形态导致。
- E0 基线对照（B）：test Accuracy 0.8125，Macro-F1 0.8128；E0 中 bean_rust 召回最低（0.6977），可重点观察本组是否改善该类而不显著牺牲其他类。
