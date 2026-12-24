# 组长 L1：分类头轻量化

分支：`lab3-leader-lightweight`。本目录只负责组长任务，不修改其他成员的训练、数据、评价模块或模型工厂。

## 已完成范围

- `../../models/optimized_cnn.py`：保留 SimpleCNN 的三层卷积、激活、池化；分类头替换为 GAP → Flatten → Linear(64,3)，输出原始 logits。
- `test_model.py`：合成输入的形状、原始 logits、同权重骨干等价、梯度与参数预算检查。梯度检查只做 backward，不创建优化器、不更新权重。
- `inspect_model.py`：输出实际参数量和逐层形状，支持保存 JSON/CSV；不读取图片数据、不训练。
- `run.py`：独立训练/评价入口，复用 B 的冻结函数；正式 L1 已完成 10 轮、检查点重载验证、测试与四图，E0 直接引用 B 的交付结果，未重训。

在 `lab3/plant_disease_cnn_assignment/` 运行：

```powershell
python -B -X utf8 tasks/lightweight/test_model.py
python -B -X utf8 -m tasks.lightweight.test_run
python -B -X utf8 tasks/lightweight/inspect_model.py --output-dir ../experiments/L1/preflight
```

前提是已包含 B 的 PR #32，且 Python 环境已安装框架依赖。检查和运行入口直接构造 OptimizedCNN，不修改公共模型工厂、数据或训练模块。B 的固定数据划分和图像摘要已核对；本地使用 datasets/beans 的目录联接映射原始 train/validation/test，无复制补数或混合重划分。

## 正式运行与恢复

准备好 B 约定的数据后，在工程根目录运行以下命令。训练默认在被忽略的 `outputs/L1/reproductions/run-NNN/` 自动创建新目录，打印实际路径；记录、配置与 best.pt 放在同一目录。仓库已有正式结果不会阻止复现，也不会被覆盖。

```powershell
python -B -X utf8 -m tasks.lightweight.run train
```

需要固定自己的复现目录时可显式指定。该目录必须不存在，且不得覆盖、包含或位于正式结果目录中。训练只用 train/val，按最低验证损失冻结检查点，随后用同一个 `--run-dir` 评价 test 并绘图：

```powershell
python -B -X utf8 -m tasks.lightweight.run train --run-dir outputs/L1/reproductions/my-run
python -B -X utf8 -m tasks.lightweight.run evaluate --run-dir outputs/L1/reproductions/my-run
```

第二条命令从该运行读取 run.json、history.csv 和 best.pt，结果写入该目录的 evaluation/。对自动分配的目录，将 `my-run` 换成训练时打印的 `run-NNN`。重复使用已有训练目录会报错，保留此前结果。

只复核发布的正式权重时，先按[附件说明](../../../experiments/L1/seed-42/checkpoint.md)下载、校验并解压，然后执行：

```powershell
python -B -X utf8 -m tasks.lightweight.run evaluate --checkpoint outputs/L1/seed-42/best.pt --output outputs/L1-recheck
```

正式配置直接从 E0 config 的 Config 字段继承，仅把 model_name 改为 optimized。原始实验的记录、配置、环境、预测、指标、对比表与四图保存在 `lab3/experiments/L1/seed-42/`，对应训练源码提交 `16d3b9d`；后续入口修复没有重训或改写这些数值。默认不带 `--run-dir` 的 evaluate 使用正式记录，输出默认写入 `outputs/L1-recheck/`，不覆盖正式材料。权重通过 [GitHub 预发布附件](https://github.com/ma-yinuo/ouc26-AI2/releases/tag/lab3-l1-seed42-epoch10)分发，校验值和下载命令见[检查点说明](../../../experiments/L1/seed-42/checkpoint.md)。

## 结论与限制

三分类时，SimpleCNN 参数 2,121,251，L1 参数 23,779，减少约 98.8790%。测试 Accuracy 从 E0 的 81.25% 降至 L1 的 67.97%，Macro-F1 从 81.28% 降至 67.39%。压缩目标达成，但本次预算未保持基线效果，不能称为精度优化成功。

准备材料见 [L1 静态分析](../../../experiments/L1/preflight/analysis.md)，正式结果见 [L1 分析](../../../experiments/L1/seed-42/analysis.md)。L1 在本机 Ryzen 7 8745H、PyTorch 2.9.1 CPU 上运行；B 使用 Ryzen 9 7940HX、PyTorch 2.8.0。跨设备耗时不解释为加速，跨版本单种子性能差异也不作严格的独立因果归因。

## 交付状态

模型、独立入口、检查、正式实验、分析和对应报告小节位于 `lab3-leader-lightweight`，见 [PR #33](https://github.com/ma-yinuo/ouc26-AI2/pull/33)，尚未合并。已补齐检查点下载与独立复现目录，12 项模型/入口检查和隔离的单轮联通检查通过；联通结果不进入正式对比表。完整证据见 [复现检查](../../../experiments/L1/reproducibility-check/README.md)。全组总表和最终报告仍需等待 A/C/D 完整交付，本次未为追求提升调整正式方案或重跑 E0。
