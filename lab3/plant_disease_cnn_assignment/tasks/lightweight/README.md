# 组长 L1：分类头轻量化（准备阶段）

分支：`lab3-leader-lightweight`。本目录只负责组长任务，不修改其他成员的训练、数据、评价模块或模型工厂。

## 已实现范围

- `../../models/optimized_cnn.py`：保留 SimpleCNN 的三层卷积、激活、池化；分类头替换为 GAP → Flatten → Linear(64,3)，输出原始 logits。
- `test_model.py`：合成输入的形状、原始 logits、同权重骨干等价、梯度与参数预算检查。梯度检查只做 backward，不创建优化器、不更新权重。
- `inspect_model.py`：输出实际参数量和逐层形状，支持保存 JSON/CSV；不读取图片数据、不训练。

在 `lab3/plant_disease_cnn_assignment/` 运行：

```powershell
python -B -X utf8 tasks/lightweight/test_model.py
python -B -X utf8 tasks/lightweight/inspect_model.py --output-dir ../experiments/L1/preflight
```

前提是当前框架的 `models/simple_cnn.py` 可用，Python 环境已安装 PyTorch。这里直接构造模型，不依赖尚未实现的 `build_model`、`main.py` 或 B 的训练入口。原始 SimpleCNN 来自本地课程框架，本次不修改它；检查报告保存其文件哈希，B 交接后重新核对骨干和参考版本。

## 当前结论与限制

三分类时，SimpleCNN 参数 2,121,251，L1 参数 23,779，减少约 98.8790%。仅比较结构与参数，不能据此宣称推理更快、训练更快或准确率更高。变尺寸前向只是接口健壮性检查，正式对照仍固定 128×128。

准备材料见 [L1 静态分析](../../../experiments/L1/preflight/analysis.md)。正式训练不在本轮执行，不生成正式 seed-42 指标、训练曲线或检查点。

## B 交接后继续

1. 接收固定官方划分、类别映射、有效样本清单、E0 配置、运行环境和冻结基础代码。
2. 对照报告中的参考哈希，确认 SimpleCNN 骨干未变；如有合法变更，先同步 L1 并重做本目录检查。
3. 在组长本任务内接入 L1 运行入口，复用 B 的稳定工具，保持与 E0 相同的训练条件，仅更换分类头。
4. 自行完成正式 L1 训练、测试、绘图和报告；直接引用 B 的合格 E0 结果，不重跑 E0。
