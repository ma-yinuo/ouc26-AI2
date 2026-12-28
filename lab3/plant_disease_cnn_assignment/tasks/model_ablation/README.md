# C：ImprovedCNN 与 BN/Dropout 四格消融

本目录实现 C 的 Task 2：参考 ImprovedCNN 的 E2，以及固定骨架的四格消融 C00/C10/C01/E2。正式材料在 `lab3/experiments/<ID>/seed-42/`，报告小节在 `lab3/report/sections/c-task2-model-ablation.md`。

## 四组设置

| 编号 | BN | 分类头 Dropout | 用途 |
| --- | --- | ---: | --- |
| E2 | 开 | 0.3 | 参考改进模型，四格双开组，D 的冻结对照 |
| C00 | 关 | 0 | 无正则对照 |
| C10 | 开 | 0 | C10-C00：BN 单项作用 |
| C01 | 关 | 0.3 | C01-C00：Dropout 单项作用；自主组合二 |

四组只改变 BN 和 Dropout：关闭 BN 时用恒等映射替换 `BatchNorm2d`；Dropout=0 时用恒等映射替换 `Dropout`。卷积通道（32/64/128）、卷积偏置、池化、分类头和其他训练设置不变。四组均使用 E1 的参考增强；数据为 Beans 官方划分，batch 32、Adam、学习率 0.001、weight_decay=0、10 轮、seed 42、无早停/调度/采样，按最低验证损失选权重。

## 运行

在包含 `main.py` 的工程目录，使用已安装 `requirements.txt` 依赖的 Python 环境。复核下面的四组冻结结果只运行推理。

```bash
python -m tasks.model_ablation.check
python -m tasks.model_ablation.verify
```

`verify --experiment E2` 可单独复核 E2。完整命令支持 `--data-dir` 指定 B 的 Beans 根目录，`--checkpoint` 指定单组的原始 ZIP 或解压后的 best.pt。默认优先加载 `outputs/model_ablation/<ID>/seed-42/best.pt`，其次从提交包随附的 `lab3/.local/checkpoints/` 读取原始 ZIP。D 的独立验收步骤见[交接说明](../../../docs/c-e2-handoff.md)。

独立重训的入口为 `python -m tasks.model_ablation.run --experiment all`；也可指定 E2、C00、C10 或 C01。每组按最低验证损失保存权重。首次运行写入正式目录，已有结果、权重或附件时，新的结果、权重和 ZIP 使用同一个空闲的 `attempt-NN` 子目录。训练入口生成运行记录、指标、逐图预测与图表，实验分析由负责人撰写。

## 结果（seed 42，单次运行）

| 实验 | BN | Dropout | 选中轮 | 验证 Accuracy | 测试 Accuracy | Macro-F1 | 参数量 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E2 | 开 | 0.3 | 6 | 76.69% | 74.22% | 73.68% | 94,083 |
| C00 | 关 | 0 | 9 | 71.43% | 70.31% | 70.13% | 93,635 |
| C10 | 开 | 0 | 10 | 77.44% | 76.56% | 76.58% | 94,083 |
| C01 | 关 | 0.3 | 9 | 68.42% | 68.75% | 68.20% | 93,635 |

以上为 C 四格内部结果；E2 低于 E1/E0 的对比和完整讨论见报告小节。检查点 ZIP 与 SHA-256 见各实验目录的 `checkpoint.md`；E2 向 D 的交接见 `lab3/docs/c-e2-handoff.md`。
