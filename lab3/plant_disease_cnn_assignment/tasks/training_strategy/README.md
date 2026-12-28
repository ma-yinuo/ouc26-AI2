# D：训练策略与易混类别优化

本目录属于成员 D，负责 Task 3 的训练策略与易混类别优化方向：

- T1：在 E2（ImprovedCNN + BN + Dropout 0.3）基础上加入 `ReduceLROnPlateau` 和早停。
- S1：在 E2 基础上加入 `WeightedRandomSampler` 类别采样。

不改动 B 的 E0 训练逻辑和 C 的 `tasks/model_ablation`，只新增 D 独立入口。

## 配置

`configs.py`：

- T1：`scheduler_name="reduce_lr"`，`early_stopping_patience=4`
- S1：`sampler_strategy="weighted"`

E2 基座参数与 C 的 E2 一致：ImprovedCNN、BN=True、Dropout=0.3、reference augmentation、10 epochs、lr=0.001、seed=42。

## 运行

在 `lab3/plant_disease_cnn_assignment` 目录下：

```bash
python -m tasks.training_strategy.check
python -m tasks.training_strategy.run --experiment T1
python -m tasks.training_strategy.run --experiment S1
```

复核：

```bash
python -m tasks.training_strategy.verify --experiment T1
python -m tasks.training_strategy.verify --experiment S1
```

绘图：

```bash
python -m tasks.training_strategy.plot --experiment all
```

## 输出

结果目录：

```text
lab3/experiments/T1/seed-42/
lab3/experiments/S1/seed-42/
```

每个目录包含：

- `config.json`
- `history.csv`
- `metrics.json`
- `confusion_matrix.csv`
- `validation_predictions.csv`
- `predictions.csv`
- `run.json`
- `best.pt`
- 绘图后：`history.png`、`confusion_matrix.png`、`correct_examples.png`、`wrong_examples.png`

## 注意

- 当前数据集三类接近均衡（train 345/348/341），`WeightedRandomSampler` 权重近似相等，S1 收益有限，报告需如实说明。
- 训练使用验证损失选择模型，测试集只在最终评估使用。