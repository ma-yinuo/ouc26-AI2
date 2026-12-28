# C10 模型检查点 · ImprovedCNN · seed 42

成员 C 提交包在 `lab3/.local/checkpoints/C10-ImprovedCNN-seed42-epoch10.zip` 随附原始权重 ZIP，解压后包含 `best.pt` 和训练时的 `run.json`。正式目录的 [run.json](run.json) 与附件内记录一致。在工程目录运行 `python -m tasks.model_ablation.verify --experiment C10` 可直接复核；已有独立权重时可追加 `--checkpoint 路径/best.pt`。

| 文件 | 字节数 | SHA-256 |
| --- | ---: | --- |
| `C10-ImprovedCNN-seed42-epoch10.zip` | 355,627 | `9ffa744eb11c754fafc231c5068c09ec98de00114ffd9aa6efde46092ed232be` |
| `best.pt` | 385,543 | `17f44fe796538bb637d616474f17c275978dfd0f3c38e4df305f4f0dac8175f0` |

## 构造与恢复

配置为 BN 开、Dropout=0.0；三组卷积通道为 32、64、128，使用全局平均池化，分类头为 Dropout + 128→3。按如下方式重建并加载状态字典：

```python
from models.improved_cnn import ImprovedCNN
model = ImprovedCNN(num_classes=3, use_batchnorm=True, dropout=0.0)
```

存档包含 `config`、`model_state_dict`、`class_to_idx`、`selected_epoch`、`val_loss`、`val_accuracy`，不含优化器状态。`tasks.model_ablation.run.load_experiment_checkpoint` 会按存档配置重建模型并执行 `eval()`。类别编号为角斑病 0、豆锈病 1、健康 2，输入为 RGB 128×128，按框架均值和标准差标准化。

```python
from tasks.model_ablation.run import load_experiment_checkpoint
import torch

model, state = load_experiment_checkpoint('best.pt', torch.device("cpu"))
classes = sorted(state["class_to_idx"], key=state["class_to_idx"].get)
```

## 选中结果

完整训练 10 轮后按最低验证损失选中第 10 轮，验证交叉熵 0.539424，验证集判对 103/133（77.44%）。相同权重在官方测试集判对 98/128（76.56%），Macro-F1 为 76.58%。训练时 Git 基准、文件摘要和环境见 [run.json](run.json) 与 [metrics.json](metrics.json)。
