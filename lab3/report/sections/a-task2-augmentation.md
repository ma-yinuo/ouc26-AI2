# Task 2 数据增强与 Task 3 病斑保留增强（成员 A：E1 / A1）

## 1. 问题与目标

B 的 Task 1 基线 E0 显示：SimpleCNN 在第 5 轮达到最低验证损失后迅速过拟合（第 10 轮训练准确率 99.71%、验证准确率 75.94%、验证损失从 0.5660 升至 1.0007），测试 Accuracy 81.25%、Macro-F1 81.28%；错分中 `bean_rust → angular_leaf_spot` 达 11 次，病害误判为健康 4 次。本部分承担两项任务：

- **E1（Task 2 数据增强）**：在完全相同网络与训练设置下，只加入框架参考训练增强，检验 E1-E0 的验证与测试变化，并把 E1 作为 C 的 E2/四格消融的训练增强基准（一次性交接，不重跑 E1）。
- **A1（Task 3 病斑保留增强，自主组合一）**：针对任务书提出的"裁剪可能去掉叶片边缘病斑、颜色扰动可能改变病斑与健康组织色差"设计自拟温和增强，比较 A1-E1 的整体策略效果，并用增强示例与错分样本讨论病斑保留与边缘风险。

## 2. 方法与对照

基础包为 B 冻结的 `lab3-b-baseline`（提交 `c9daad9`）。本组采用"基线基础包冻结 + 各任务独立扩展"：A 在 `plant_disease_cnn_assignment/tasks/augmentation/` 实现变换与入口，直接调用 B 的 `build_dataloaders`、`setup_device_and_seed`、`build_model`、`build_criterion`、`build_optimizer_and_scheduler`、`fit`、`evaluate`、`evaluate_test`、`records` 和 `visualize`，不修改 B 的文件。A1 通过在进程内绑定 B 的 `build_custom_transforms` 钩子接入，训练数据、划分、类别编号与评估变换原样继承。

| 固定条件（E0 / E1 / A1 完全一致） | 设置 |
| --- | --- |
| 数据与映射 | Beans 官方划分，1,034 / 133 / 128；`class_to_idx = {angular_leaf_spot:0, bean_rust:1, healthy:2}`；按 B 的 `data_manifest.csv` 校验 1,295 张 500×500 RGB 及 SHA-256 |
| 输入与归一化 | RGB 128×128；`mean=(0.485,0.456,0.406)`，`std=(0.229,0.224,0.225)`；模型输入 `[N,3,128,128]`，输出 `[N,3]` logits |
| 评估变换 | `Resize((128,128)) + ToTensor + Normalize`，确定性、固定顺序，不随机增强 |
| 模型 | SimpleCNN，2,121,251 参数（卷积 23,584 + 分类头 2,097,667）；从头训练，不加载 E0 权重 |
| 训练 | batch 32、Adam、CrossEntropyLoss、lr 0.001、weight_decay 0、10 轮、seed 42；无早停/调度/采样 |
| 选轮 | 最低验证 loss，并列取更早轮；恢复选中权重后评价 |

| 实验 | 训练变换（仅此项不同） | 设计说明 |
| --- | --- | --- |
| E0 | `Resize((128,128)) + ToTensor + Normalize` | B 的基线，无增强 |
| E1 | `Resize((144,144))` → `RandomResizedCrop(128, scale=0.8~1.0)` → `RandomHorizontalFlip(0.5)` → `ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2)` → `ToTensor + Normalize` | 与 B 的 `transforms.train_tf_aug` 完全一致；裁剪与较强颜色扰动可能损失边缘病斑与色差 |
| A1 | `Resize((128,128))` → `RandomHorizontalFlip(0.5)` → `RandomRotation(±10°, fill=0, expand=False)` → `ColorJitter(brightness=0.1, contrast=0.1)` → `ToTensor + Normalize` | 不随机裁剪、不随机擦除、不扰动饱和度；只保留小幅姿态与光照变化，尽量保住病斑数量和颜色对比 |

随机增强只用于训练集；验证/测试全程确定性。A1 与 E1 同时改变了裁剪、旋转与颜色扰动强度，属于**整体增强策略对比**，不能把差异归因于某一个算子。

## 3. 实际设置与运行

正式运行命令（从 `lab3/plant_disease_cnn_assignment/` 执行，B 基础包合入 `main` 后使用默认路径）：

```bash
python -m tasks.augmentation.runner --experiment all
python -m tasks.augmentation.verify_pipeline   # 合成小图端到端自检，不写正式结果
```

- 环境与硬件：Windows 11、Python 3.13.0、PyTorch 2.8.0+cpu、torchvision 0.23.0+cpu、Intel Core i7-14650HX、CPU；E1 训练+逐轮验证 133.81 s，A1 116.80 s（与 B 的 E0 111.97 s 跨机器，不能直接换算为算法加速倍数）。
- 检查点：E1、A1 权重已上传至 GitHub Release `lab3-a-checkpoints`（不提交大二进制），附件直链、SHA-256 与恢复方法见各实验目录的 `checkpoint.md` 与 `run.json`。
- 正式结果目录：`../../experiments/E1/seed-42/`、`../../experiments/A1/seed-42/`；每目录含 `config.json`、`history.csv`、`run.json`、`validation_predictions.csv`、`checkpoint.md`、`metrics.json`、`predictions.csv`、`confusion_matrix.csv`、`summary.csv`、`analysis.md` 与 `figures/`。

## 4. 结果与图表

### 4.1 总体指标（测试集 128 张，seed 42）

| 实验 | 选中轮 | 验证 Accuracy | 测试 Accuracy | Macro-Precision | Macro-Recall | Macro-F1 | 病害→健康 | 参数量 | 训练耗时 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E0（B） | 5 | 77.44% | 81.25% | 82.04% | 81.30% | 81.28% | 4 | 2,121,251 | 111.97 s（异机） |
| E1（A） | 7 | 76.69% | 81.25% | 81.55% | 81.30% | 81.38% | 4 | 2,121,251 | 133.81 s |
| A1（A） | 10 | 78.20% | 84.38% | 84.54% | 84.44% | 84.38% | 3 | 2,121,251 | 116.80 s |

E1 相对 E0：测试 Accuracy 持平（81.25%），Macro-F1 仅 +0.0010，Macro-Precision -0.0049；但训练/验证差距显著缩小。A1 相对 E1：测试 Accuracy +3.13 pp（104→108 张判对）、Macro-F1 +3.00 pp、Macro-Precision +3.00 pp、Macro-Recall +3.14 pp，病害误判为健康由 4 张降至 3 张。

### 4.2 逐类召回与混淆矩阵（行真实、列预测）

| 类别（support） | E0 召回 | E1 召回 | A1 召回 | A1-E1 |
| --- | ---: | ---: | ---: | ---: |
| angular_leaf_spot (43) | 0.8605 | 0.7674 | 0.8605 | +0.0930 |
| bean_rust (43) | 0.6977 | 0.7907 | 0.7442 | **-0.0465** |
| healthy (42) | 0.8810 | 0.8810 | 0.9286 | +0.0476 |

原始混淆矩阵：

- E0：`[[37,4,2],[11,30,2],[3,2,37]]`；主要错分为 `bean_rust → angular_leaf_spot` 11 次。
- E1：`[[33,8,2],[7,34,2],[1,4,37]]`；双向角斑病/豆锈病混淆（8 与 7 次），`bean_rust` 召回升至 0.7907，但 `angular_leaf_spot` 召回降至 0.7674，总体抵消。
- A1：`[[37,5,1],[9,32,2],[1,2,39]]`；角斑病与健康召回均提高，但 `bean_rust → angular_leaf_spot` 仍达 9 次，`bean_rust` 召回比 E1 下降 0.0465。**A1 的整体提升并非各类一致提升**，这一点对 D 的易混类别优化（S1）有直接参考价值。

### 4.3 训练曲线与过拟合

| 实验 | 第 10 轮 train/val loss | 第 10 轮 train/val acc | train-val 准确率差 | 曲线观察 |
| --- | --- | --- | ---: | --- |
| E0 | 0.0281 / 1.0007 | 99.71% / 75.94% | 23.77 pp | 第 5 轮后验证损失单调上升，明显过拟合 |
| E1 | 0.4429 / 0.4926 | 81.14% / 81.95% | -0.81 pp | 训练进程放缓，验证损失在 0.48~0.68 波动，无明显发散；按最低验证 loss 选第 7 轮而非第 10 轮 |
| A1 | 0.4020 / 0.4907 | 83.66% / 78.20% | 5.46 pp | 温和增强下仍存在一定训练-验证差距，但较 E0 大幅收敛；第 8 轮验证损失跳升至 0.6189，第 10 轮回落到最低 |

图表链接（均来自本人正式实验目录）：

- E1：[训练曲线](../../experiments/E1/seed-42/figures/history.png) · [混淆矩阵](../../experiments/E1/seed-42/figures/confusion_matrix.png) · [正确样本](../../experiments/E1/seed-42/figures/examples-correct.png) · [错误样本](../../experiments/E1/seed-42/figures/examples-wrong.png) · [增强示例](../../experiments/E1/seed-42/figures/augmentation-preview.png)
- A1：[训练曲线](../../experiments/A1/seed-42/figures/history.png) · [混淆矩阵](../../experiments/A1/seed-42/figures/confusion_matrix.png) · [正确样本](../../experiments/A1/seed-42/figures/examples-correct.png) · [错误样本](../../experiments/A1/seed-42/figures/examples-wrong.png) · [增强示例](../../experiments/A1/seed-42/figures/augmentation-preview.png)

## 5. 病斑保留与错分讨论

- **E1 增强示例**：`RandomResizedCrop(0.8~1.0)` 的若干次采样切掉了叶片一角或大部分叶面（如角斑病、豆锈病首图第 2 次增强），叠加 0.2 的亮度/对比度/饱和度扰动会改变病斑与叶组织的颜色差异，与任务书对裁剪/颜色风险的担忧一致。
- **A1 增强示例**：三张增强图均保留了完整叶面与原有斑点，颜色变化轻微，符合"病斑保留"设计；代价是 `RandomRotation(±10°, expand=False, fill=0)` 引入少量黑色三角角区（可见于角斑病、豆锈病与健康首图的部分增强结果），属于可观察的边缘风险，但角区主要落在背景，在本组结果中未造成健康漏判增加（病害→健康 4→3 张）。
- **仍易混淆的类别**：两组中角斑病与豆锈病互相误判占错分主体（E1 15/24，A1 14/20），与 E0 的 `bean_rust → angular_leaf_spot` 主导相比，参考增强使混淆更对称，而 A1 并未消除 `bean_rust` 漏判。两种病害在早期照片中斑点颜色与叶面纹理接近，温和增强保留了这些细微线索却不足以完全区分；这一结论与逐图错分样本一致。
- **泛化解读**：E1 证明了参考增强能抑制 E0 的严重过拟合（训练-验证差距从 23.77 pp 收敛到 -0.81 pp），但在本组冻结的"最低验证 loss"选轮口径下测试准确率没有上升，因此不能声称 E1 提高了识别精度；A1 则在相同口径下取得了 Accuracy 与 Macro-F1 的同步提升，同时把病害漏判为健康从 4 张降到 3 张。

## 6. E1 → C 交接说明

E1 的完整配置、逐轮记录、指标、预测、混淆矩阵与图表索引见 `../../experiments/E1/seed-42/` 和 `../../plant_disease_cnn_assignment/tasks/augmentation/E1_HANDOFF_TO_C.md`。关键对照值：E1 选中第 7 轮，验证 Accuracy 76.69%，测试 Accuracy 81.25%，Macro-F1 81.38%，参数 2,121,251，训练 133.81 s（Intel i7-14650HX / CPU）。C 只需引用该结果做 E1-E2 整体对比并沿用同一参考增强，不重跑 E1。

## 7. 局限

1. 单种子（42）单次观察，4 张 vs 3 张病害漏判、+3.13 pp 等差异均只称"本次观察"，不宣称统计显著；若要支持稳定改善，需按小组规范对冻结对照成对补种子 2026、3407。
2. A1-E1 同时改变多个增强算子，不能把提升单独归因于"不裁剪"或"小角度旋转"；若要单算子归因需另做消融，本组未安排。
3. E0 在 B 的机器、E1/A1 在本机训练，耗时不可直接比较；三组模型结构相同，参数量可直接比较。
4. 检查点权重通过 GitHub Release 附件链接与 SHA-256 索引交付，不提交大二进制；原始本地文件位于 Git 忽略的 `.local/checkpoints/`，仅作本地复核。

## 8. 核对清单

- [x] E0-E1 同网络增强前后验证与测试比较（保留 E0 曲线与结果）
- [x] A1 自拟病斑保留增强的设计依据、增强强度与边缘风险解释
- [x] E1/A1 各自的训练曲线、混淆矩阵、正误样本图、增强示例、逐类指标与 summary
- [x] 自主组合一（A1）与 E1 的整体策略对比及局限说明
- [x] E1 固定配置与结果一次性交接给 C 的索引文档
