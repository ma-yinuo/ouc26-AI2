# 成员 A：数据增强实验（E1 / A1）

本目录只包含成员 A 的实现与运行入口，复用 B 冻结基础包（`lab3-b-baseline`，提交 `c9daad9`），**不修改 B 的任何文件**。

## 实验定义

| 编号 | 与 E0 的差异 | 训练增强 | 用途 |
| --- | --- | --- | --- |
| E1 | 仅训练变换不同 | `Resize((144,144))` → `RandomResizedCrop(128, scale=0.8~1.0)` → `RandomHorizontalFlip(0.5)` → `ColorJitter(0.2, 0.2, 0.2)` → `ToTensor` → `Normalize(mean, std)`，与 B `transforms.train_tf_aug` 一致 | E1-E0 同网络增强效果；一次性交 C 作 E1-E2 对照 |
| A1 | 仅训练增强策略不同（相对 E1） | `Resize((128,128))` → `RandomHorizontalFlip(0.5)` → `RandomRotation(±10°, fill=0, expand=False)` → `ColorJitter(brightness=0.1, contrast=0.1)` → `ToTensor` → `Normalize(mean, std)`；不裁剪、不擦除、不扰动饱和度 | 病斑保留自拟温和增强；自主组合一，A1-E1 策略对比 |

两者共用 B 的 SimpleCNN、官方划分、RGB 128×128、归一化 `(0.485,0.456,0.406)/(0.229,0.224,0.225)`、batch 32、Adam、交叉熵、10 轮、lr 0.001、weight_decay 0、seed 42、最低验证 loss 选轮（并列取早轮）、确定性评估变换。随机增强只用于训练。

## 运行

B 的基础包合入 `main` 且 Beans 数据按 B 清单放好后，从 `lab3/plant_disease_cnn_assignment/` 目录执行：

```bash
python -m tasks.augmentation.runner --experiment all
```

独立运行单个实验：

```bash
python -m tasks.augmentation.runner --experiment E1
python -m tasks.augmentation.runner --experiment A1
```

若 B 的 PR 尚未合入，可先用 B 的交接工作区作为 `--baseline-root`（该目录需包含 `config.py/data.py/train.py/test.py/records.py/visualize.py/models/` 与 `datasets/beans/`）：

```bash
python -m tasks.augmentation.runner --experiment all --baseline-root <B基础包路径>
```

代码自检（合成小图，输出仅在临时目录，不写正式结果）：

```bash
python -m tasks.augmentation.verify_pipeline
```

## 文件说明

- `transforms.py`：E1/A1 训练变换、与 B 一致的评估变换、A1 的 `build_custom_transforms` 兼容函数及增强示例生成。
- `config.py`：读取 B 冻结 `Config` 并只切换 `augmentation` / `augmentation_strategy`；同时导出可用于 `config.json` 的实际生效配置。
- `runner.py`：调用 B 的 `build_dataloaders`、`setup_device_and_seed`、`build_model`、`build_criterion`、`build_optimizer_and_scheduler`、`fit`、`evaluate`、`evaluate_test`、`records`、`visualize` 完成训练、选轮、测试、绘图和保存；A1 仅在进程内临时绑定 `transforms.build_custom_transforms`。
- `verify_pipeline.py`：用 B 冻结代码 + 合成小图检查全流程与材料字段。

每个正式实验的全部材料写入 `lab3/experiments/<E1|A1>/seed-42/`，包括 `config.json`、`history.csv`、`run.json`、`validation_predictions.csv`、`checkpoint.md`、`metrics.json`、`predictions.csv`、`confusion_matrix.csv`、`summary.csv`、`analysis.md` 与 `figures/`（历史曲线、混淆矩阵、正误样本、增强示例）。权重存于 Git 忽略的 `lab3/.local/checkpoints/`，附件直链与 SHA-256 已填入各实验目录的 `checkpoint.md` 与 `run.json`（GitHub Release `lab3-a-checkpoints`）。

## A → C 一次性交接

E1 完成后通过 [E1_HANDOFF_TO_C.md](E1_HANDOFF_TO_C.md) 与 `lab3/experiments/E1/seed-42/` 一次性交 C：固定配置、训练记录、测试指标、混淆矩阵与图表索引。C 只引用，不重跑 E1；四格消融无需等待本交接。

## 边界与纪律

- 测试前固定方案，不用测试成绩回挑增强策略；单种子结果仅作本次观察，不宣称统计显著。
- A1 与 E1 同时改变多个算子，属于整体策略对比，不能把差异归因到单一算子。
- 训练耗时与 B 的 E0 可能跨设备，不直接按时间比解释为算法加速；参数量相同可直接比较。
- 图表链接与报告小节见 `lab3/report/sections/a-task2-augmentation.md`。
