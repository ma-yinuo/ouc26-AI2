# E0 模型检查点 · SimpleCNN · seed 42

B 将 `E0-SimpleCNN-seed42-epoch05.zip` 作为 **B 基线 PR 附件**单独分发。若 PR 中没有附件，请向 B 索取同名压缩包。Git 仓库只保存代码、记录与校验值。详细环境和数据准备见[基线交接说明](../../../docs/baseline-handoff.md)。

| 文件 | 字节数 | SHA-256 |
| --- | ---: | --- |
| `E0-SimpleCNN-seed42-epoch05.zip` | 7,868,190 | `7d9d2214a2636be0b8ede2acc5f3fd00f50c6f5ae03ad1f78606ef2fb64230dc` |
| `best.pt` | 8,489,493 | `857510fecefc5fb8fdccaced830bb04604bef2db89279fd1bcb5150e099ea68c` |

压缩包根目录只含 `best.pt` 和对应的 [run.json](run.json)。将两者解压至工程目录下的 `outputs/E0-shared/`，与个人训练输出分开。运行 `python check_handoff.py` 会先按仓库记录核验权重，再执行三张验证图推理。若需复算整个验证集，可运行 `python main.py --verify outputs/E0-shared/best.pt`。该命令要求权重旁有 `run.json`，并能读到 train 和 val 两个划分。

使用 [config.json](config.json) 的输入变换和类别映射，编号依次为角斑病 0、豆锈病 1、健康 2。用 `main.load_checkpoint(path, torch.device("cpu"))` 恢复模型和状态字典。存档含 `config`、`model_state_dict`、`class_to_idx`、`selected_epoch`、`val_loss` 和 `val_accuracy`，供推理和复核使用，不含优化器状态。

完整训练 10 轮后，按最低验证损失选中第 5 轮，交叉熵 0.566014，验证集判对 103/133（77.44%）。相同权重在[官方测试集](metrics.json)判对 104/128（81.25%）。训练时的 Git 基准、未提交状态和文件摘要保留在 [run.json](run.json) 中。
