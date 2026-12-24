# E2 模型检查点 · ImprovedCNN · seed 42

成员 C 提交包在 `lab3/.local/checkpoints/E2-ImprovedCNN-seed42-epoch06.zip` 随附原始权重 ZIP，解压后包含 `best.pt` 和训练时的 `run.json`。正式目录的 [run.json](run.json) 与附件内记录一致。在工程目录运行 `python -m tasks.model_ablation.verify --experiment E2` 可直接复核；已有独立权重时可追加 `--checkpoint 路径/best.pt`。

| 文件 | 字节数 | SHA-256 |
| --- | ---: | --- |
| `E2-ImprovedCNN-seed42-epoch06.zip` | 355,599 | `3a852c6400af02ebee7c5a6aab68915f17dce533deb209dbb2e57269476fff7b` |
| `best.pt` | 385,543 | `a6ec8c0300ce68493327eeca90d1cf2c79895ec4da4fc1ece54b265f2cdfe585` |

## 构造与恢复

配置为 BN 开、Dropout=0.3；三组卷积通道为 32、64、128，使用全局平均池化，分类头为 Dropout + 128→3。按如下方式重建并加载状态字典：

```python
from models.improved_cnn import ImprovedCNN
model = ImprovedCNN(num_classes=3, use_batchnorm=True, dropout=0.3)
```

存档包含 `config`、`model_state_dict`、`class_to_idx`、`selected_epoch`、`val_loss`、`val_accuracy`，不含优化器状态。`tasks.model_ablation.run.load_experiment_checkpoint` 会按存档配置重建模型并执行 `eval()`。类别编号为角斑病 0、豆锈病 1、健康 2，输入为 RGB 128×128，按框架均值和标准差标准化。

```python
from tasks.model_ablation.run import load_experiment_checkpoint
import torch

model, state = load_experiment_checkpoint('best.pt', torch.device("cpu"))
classes = sorted(state["class_to_idx"], key=state["class_to_idx"].get)
```

## 选中结果

完整训练 10 轮后按最低验证损失选中第 6 轮，验证交叉熵 0.584789，验证集判对 102/133（76.69%）。相同权重在官方测试集判对 95/128（74.22%），Macro-F1 为 73.68%。训练时 Git 基准、文件摘要和环境见 [run.json](run.json) 与 [metrics.json](metrics.json)。
