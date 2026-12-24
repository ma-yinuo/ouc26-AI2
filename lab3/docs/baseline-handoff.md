# B 基线交接 · Task 1 · E0

**接收人完成第 1～3 步即可开工。** 下载 B 提供的权重包，运行一次三张验证图片的推理检查。E0 已经训练和评价完毕。只做模型对比时，直接引用[汇总行](../experiments/E0/seed-42/summary.csv)和[实验报告](../report/sections/b-task1-baseline.md)。

| 需要做的事 | 入口 |
| --- | --- |
| 验收基础包 | `python check_handoff.py` |
| 预测自己的叶片图片 | `python check_handoff.py "leaf.jpg"` |
| 实现新实验 | 第 4 节的复用示例，使用自己的模型、实验编号和结果目录 |
| 查基线设置和结果 | 第 5 节，或直接查看 [E0 材料目录](../experiments/E0/seed-42/) |

## 1. 取得代码与环境

代码分支为 `lab3-b-baseline`，合入后从已包含该 PR 的 `main` 同步到个人分支。合并前需要独立试用时，在仓库根目录运行以下命令。它会在相邻目录建立独立工作区，不切换你正在开发的分支。已有本次代码的组员可跳过。

```powershell
git fetch origin
git worktree add --detach ../ouc26-AI2-E0 origin/lab3-b-baseline
Set-Location ../ouc26-AI2-E0
```

在包含本交接文档的仓库根目录记录版本，然后进入 Python 工程。下文的 Python 命令均从包含 `main.py` 的目录运行。

```powershell
git log -1 --format=%H -- lab3/docs/baseline-handoff.md
Set-Location lab3/plant_disease_cnn_assignment
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

已有兼容环境可以复用。在 PyCharm 中直接打开 `lab3/plant_disease_cnn_assignment` 并选择对应解释器。若 PowerShell 限制激活脚本，使用 `.\.venv\Scripts\python.exe` 代替下文的 `python`，包括安装依赖时。

本次实测为 Windows 11、Python 3.13.7、PyTorch 2.8.0+cpu、torchvision 0.23.0+cpu、NumPy 2.1.2、Pillow 13.0.0、scikit-learn 1.9.0、Matplotlib 3.10.6。[requirements.txt](../plant_disease_cnn_assignment/requirements.txt) 列出依赖名，未锁定版本。建议优先对齐 PyTorch 和 torchvision。验收使用 CPU，无需 GPU。

**版本引用。** 标识为 E0 / seed 42 / epoch 5。引用代码时记录上面查到的交接提交号及 `lab3/experiments/E0/seed-42/`。训练时 HEAD 为 `3cc280fef76221ed28e5bc912aef8bb15bd56ee1`，当时工作区有未提交实现。因此 [run.json](../experiments/E0/seed-42/run.json) 和 summary 中的 git_commit 仅作为当时的基准记录。只检出该旧提交拿不到完整代码。源文件摘要按运行时本地字节计算，换行转换会影响文本摘要。

## 2. 准备 Beans 官方划分

从老师作业框架的 `datasets/` 取出三个原始划分，或从 [Beans 文件列表](https://huggingface.co/datasets/AI-Lab-Makerere/beans/tree/main/data) 获取 train、validation、test。保留原始图片及文件名，仅将 validation 目录命名为 val。不要混合重划分或重复补图。解压后每个划分下面直接放三个类别目录。

```text
datasets/beans/
  train/{angular_leaf_spot,bean_rust,healthy}/
  val/{angular_leaf_spot,bean_rust,healthy}/
  test/{angular_leaf_spot,bean_rust,healthy}/
```

| 划分 | angular_leaf_spot = 0 角斑病 | bean_rust = 1 豆锈病 | healthy = 2 健康 | 合计 |
| --- | ---: | ---: | ---: | ---: |
| train | 345 | 348 | 341 | 1,034 |
| val | 44 | 45 | 44 | 133 |
| test | 43 | 43 | 42 | 128 |

[有效清单](../experiments/E0/seed-42/data_manifest.csv)包含 1,295 张 500×500 RGB 图像的相对路径、标签及 SHA-256。[核查结果](../experiments/E0/seed-42/data_audit.json)记录了 `train/healthy/healthy_train.120tore` 无法解码且已排除，其他来源缺少这个异常文件无须补齐。

只做三图验收时，仅需按清单放好以下三个文件。准备个人正式实验时再核对完整划分。

```text
datasets/beans/val/angular_leaf_spot/angular_leaf_spot_val.0.jpg
datasets/beans/val/bean_rust/bean_rust_val.0.jpg
datasets/beans/val/healthy/healthy_val.0.jpg
```

## 3. 下载权重并验收一次

在 B 的基线 PR 中下载附件 **E0-SimpleCNN-seed42-epoch05.zip**。如果没有看到附件，向 B 索取同名 ZIP。原始图片和权重均不随 Git 分发。以下命令假设浏览器保存到当前用户的 Downloads；如位置不同，只需改第一行。请使用独立的空目录，避免覆盖自己的训练产物。

```powershell
$zip = Join-Path $HOME 'Downloads/E0-SimpleCNN-seed42-epoch05.zip'
$expected = '7d9d2214a2636be0b8ede2acc5f3fd00f50c6f5ae03ad1f78606ef2fb64230dc'
if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne $expected) { throw 'ZIP 校验失败，请重新获取附件' }
Expand-Archive -LiteralPath $zip -DestinationPath ./outputs/E0-shared
python check_handoff.py
```

包内两个文件应位于 `outputs/E0-shared/best.pt` 和 `outputs/E0-shared/run.json`。若用其他目录，可传 `--checkpoint 路径/best.pt`。[验收脚本](../plant_disease_cnn_assignment/check_handoff.py)先比对仓库内的权重摘要，再重建模型，核对轮次、类别和三张验证图片的预测。仅加载可信来源的权重。

```text
epoch=5  [3, 3, 128, 128] -> [3, 3]
angular_leaf_spot_val.0.jpg  angular_leaf_spot  87.65%
bean_rust_val.0.jpg  bean_rust  85.72%
healthy_val.0.jpg  healthy  99.91%
PASS: E0 小批次预测与验证记录一致
```

以 PASS、形状和类别为准，跨环境小数末位可能略有差异。这批图仅检查加载和推理是否正常，正式成绩来自独立的 128 张测试图。

- **已有单张图片**时运行 `python check_handoff.py "leaf.jpg"`，也可以传多张路径，每次至多 32 张。该模式无需准备 Beans。输出是预测类别及其 Softmax 得分。
- **权重校验失败**时核对[附件校验值和存档结构](../experiments/E0/seed-42/checkpoint.md)，检查是否解压了其他实验或其他轮次的文件。
- **图片缺失或预测不一致**时先核对 `val` 路径和类别名，再运行 `python check_data.py` 对完整数据解码。将 `outputs/data_audit/data_manifest.csv` 与正式清单按路径、编号及图片摘要比较。不要覆盖正式清单来绕过校验。

## 4. 在自己的任务中复用接口

### 使用已训练模型推理

下面的 Python 片段可以在工程根目录直接运行。先执行过第 3 步以确认权重来源和摘要。替换 `image_path` 即可预测个人图片。

```python
from PIL import Image
import torch
from config import Config
from main import load_checkpoint
from transforms import build_transforms

model, state = load_checkpoint("outputs/E0-shared/best.pt", torch.device("cpu"))
_, preprocess = build_transforms(Config(**state["config"]))
image_path = "datasets/beans/val/healthy/healthy_val.0.jpg"
with Image.open(image_path) as image:
    x = preprocess(image.convert("RGB")).unsqueeze(0)
with torch.inference_mode():
    prob = model(x).softmax(dim=1)[0]
classes = sorted(state["class_to_idx"], key=state["class_to_idx"].get)
print(classes[prob.argmax().item()], prob.max().item())
```

### 训练自己的对照模型

使用 `python -m tasks.<任务目录>.<入口模块>` 从工程根目录启动自己的模块。例如 A 创建 `tasks/augmentation/run.py` 后可用 `python -m tasks.augmentation.run`。不要在导入时启动训练。下面示例仅展示 E1 如何接入公共函数，实际运行会训练 10 轮。接收验收无需执行。

```python
from config import Config
from data import build_dataloaders
from main import setup_device_and_seed
from models import build_model
from train import build_criterion, build_optimizer_and_scheduler, fit

cfg = Config(augmentation=True, augmentation_strategy="reference")
device = setup_device_and_seed(cfg)
data = build_dataloaders(cfg, include_test=False)
model = build_model(cfg).to(device)  # 本组对照从头训练
criterion = build_criterion(cfg, data["train_class_counts"], device)
optimizer, scheduler = build_optimizer_and_scheduler(model, cfg)
result = fit(model, data["train_loader"], data["val_loader"],
             criterion, optimizer, scheduler, cfg, device)
print(result["selected_epoch"], result["val_loss"], result["val_accuracy"])
```

`fit` 返回的 `result["model"]` 已恢复选中权重。它还返回 `history`、`parameters` 和 `training_seconds`。在个人入口保存选中权重、配置和类别映射，使用自己的实验编号及目录。E0 的 `main.run_experiment`、`records.run_directory` 和 `test.run_test` 均面向 E0，不要用它们给个人实验命名或写结果。

| 接口 | 使用要点 |
| --- | --- |
| [数据和变换](../plant_disease_cnn_assignment/data.py) | `build_dataloaders(cfg)` 返回 train_loader、val_loader、test_loader、classes、class_to_idx、train_class_counts。训练阶段传 `include_test=False` 时 test_loader 为 None。只改变训练变换或训练采样。 |
| [训练与验证](../plant_disease_cnn_assignment/train.py) | `evaluate(model, loader, criterion, device)` 返回 loss、accuracy、y_true、y_pred、y_prob。按真实批大小累计损失，验证和测试固定顺序。 |
| [测试](../plant_disease_cnn_assignment/test.py) | 方案和权重确定后，调用 `evaluate_test(result["model"], loaders["test_loader"], criterion, device, loaders["classes"])`，其中 `loaders = build_dataloaders(cfg)`。返回指标字典和逐图记录。 |
| [保存](../plant_disease_cnn_assignment/records.py) | 使用 `write_json(path, data)`、`write_csv(path, rows)`，path 为 Path 对象，先建立个人目录。验证逐图记录用 `prediction_rows(val_loader, scores)`。 |
| [绘图](../plant_disease_cnn_assignment/visualize.py) | 将 history、原始计数矩阵、逐图记录分别传给 `plot_history`、`plot_confusion_matrix`、`plot_prediction_examples`。显式传个人的 `experiment_id`、`seed` 和输出路径。正误样本分别传 `correct=True/False`。 |

| 成员 | 复用范围及对照 |
| --- | --- |
| A | E1 复用 [参考增强](../plant_disease_cnn_assignment/transforms.py)和 SimpleCNN，A1 在 `tasks/augmentation/` 自定义训练变换。E1 与 E0 对比时固定其他条件。 |
| C | 在 `models/improved_cnn.py` 和 `tasks/model_ablation/` 扩展参考网络，E2 和消融组使用 E1 的参考增强。E1 的正式成绩由 A 提供。 |
| D | 在 `tasks/training_sampling/` 复用评价和记录工具。T1/S1 的对照来自 C 冻结的 E2，采样目标从 E2 验证结果选取。调度器和采样器由任务入口构造。 |
| 组长 | L1 沿用 E0 的卷积骨干和无增强设置，替换分类头。直接引用本次 [summary.csv](../experiments/E0/seed-42/summary.csv) 合并总表。 |

自拟增强、采样器、轻量网络和可选实验汇总仍保留老师的扩展位置。各人按[实验矩阵](实验矩阵与记录规范.md)独立保存 `lab3/experiments/<ID>/seed-42/`。E0 权重用于复核或推理。后续对照按各自配置从头训练。

## 5. 冻结配置和结果

- **输入**为 RGB 128×128，ToTensor 后按均值 (0.485, 0.456, 0.406) 和标准差 (0.229, 0.224, 0.225) 标准化。输入 [N, 3, 128, 128]，输出 [N, 3] logits。交叉熵前不加 Softmax。
- **训练**为 batch 32、Adam、学习率 0.001、普通交叉熵、10 轮、seed 42、weight_decay=0，无增强、早停和调度。按最低验证损失选模型，并列保留较早轮次。第 5 轮验证损失 0.566014，验证准确率 103/133（77.44%）。
- **结构与代价**见[逐层尺寸表](../experiments/E0/seed-42/model_layers.csv)。三次池化后为 64×16×16，展平后 16,384→128→3。总参数 2,121,251，其中卷积部分 23,584，分类头 2,097,667。AMD Ryzen 9 7940HX、CPU 8 线程下完整训练和逐轮验证用时 111.97 秒，不含最终评价和绘图。
- **测试**判对 104/128，Accuracy 81.25%，Macro-Precision 82.04%，Macro-Recall 81.30%，Macro-F1 81.28%。真实为行，预测为列，三类宏平均，零除记 0。单种子结果仅作本次对照，不将跨设备时间差解释为算法加速。

| 需要的证据 | 文件 |
| --- | --- |
| 配置、日志、版本 | [配置](../experiments/E0/seed-42/config.json) · [逐轮记录](../experiments/E0/seed-42/history.csv) · [运行记录](../experiments/E0/seed-42/run.json) |
| 评价明细 | [验证预测](../experiments/E0/seed-42/validation_predictions.csv) · [测试预测](../experiments/E0/seed-42/predictions.csv) · [指标](../experiments/E0/seed-42/metrics.json) · [原始矩阵](../experiments/E0/seed-42/confusion_matrix.csv) |
| 图表和解读 | [训练曲线](../experiments/E0/seed-42/figures/history.png) · [混淆矩阵](../experiments/E0/seed-42/figures/confusion_matrix.png) · [正例](../experiments/E0/seed-42/figures/examples-correct.png) · [错例](../experiments/E0/seed-42/figures/examples-wrong.png) · [分析](../experiments/E0/seed-42/analysis.md) |

## 6. 可选复核与重现

以下命令相互独立，按需使用。除最后一项以外都不训练。需要完整划分时，请先按第 2 节准备数据。

| 目的 | 工程目录中的命令 |
| --- | --- |
| 核查图片、映射、网络形状 | `python check_data.py` 和 `python check_model.py` |
| 复核 133 张验证图片 | `python main.py --verify outputs/E0-shared/best.pt` |
| 复核冻结检查点的测试结果 | `python test.py --checkpoint outputs/E0-shared/best.pt --output outputs/E0-shared/evaluation` |
| 仅重绘已有四图，不覆盖正式目录 | `python visualize.py --output outputs/E0-shared/figures` |
| 独立重训 E0 | `python main.py`。首次写入 `outputs/E0/seed-42/`，同路径已有结果时写入新 attempt 子目录。可用 `--verify` 指向重训的 best.pt。 |

`test.py` 会校验冻结权重和清单的 SHA-256，只服务于这一版 E0。重新训练的权重可能随环境而变，不能替换原始结果。个人实验使用第 4 节的函数与独立输出目录。遇到公共接口问题，反馈交接提交号、运行命令、环境版本和错误信息即可。
