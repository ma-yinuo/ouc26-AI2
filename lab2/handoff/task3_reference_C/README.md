# Task 3 参照模型交接（成员 C → 组长、D）

本目录是 Task 3 服装基础实验的逐样本交接材料，供组长与 D 取用。提交规范默认逐样本预测留在本机，是否随报告一并入库由组长决定；报告中的精选证据见 `lab2/report/task3/baseline/`。全部数字来自 `python main.py --task 3 --stage validate`（固定划分、种子 42），未使用测试集。

## 1　参照模型

| 名称 | 配置 | 维度 | 验证 Accuracy | 验证 Macro-F1 | 验证错分数 |
|---|---|---|---|---|---|
| `hog_reference`（参照） | HOG + linear + `C=1` | 1,296 | 0.8515 | 0.8507 | 297 |
| `selected`（最优线性） | HOG + linear + `C=0.1` | 1,296 | 0.8775 | 0.8768 | 245 |
| `baseline` | 原始像素 + linear + `C=1` | 784 | 0.8225 | 0.8230 | 355 |

参照取 `hog_reference` 而不是搜索最优，是为了给错例分析和策略前后对照一个不随搜索浮动的共同基准；`selected` 作为更强一档同时给出，D 若把策略建在它之上也能直接对比。

HOG 设置：9 方向、4×4 像素单元、2×2 单元块、L2-Hys 归一化；预处理为 `/255`。数据指纹 `32810c6e45c28c8487d9717aac075f6674d0063ee68453fc2943f129d7a8e443`，完整配置与四个 IDX.gz 的 SHA-256 见 `reference_config.json`。

验证/拟合的复现性已核对：本目录的分数与 `svm_project/results/task3/selected_config.json` 的记录逐位一致（脚本内断言，不一致会报错）。

## 2　文件

| 文件 | 行数 | 说明 |
|---|---|---|
| `predictions_hog_reference.csv` | 2,000（全部验证样本） | 参照模型的真实/预测类别、定位信息、判决分数 |
| `predictions_selected.csv` | 2,000 | `C=0.1` 方案，同上 |
| `predictions_baseline.csv` | 2,000 | 像素基线，同上 |
| `errors_hog_reference.csv` | 297 | 参照模型错分样本（列同预测表） |
| `errors_selected.csv` / `errors_baseline.csv` | 245 / 355 | 另两套方案的错分样本 |
| `images_hog_reference/` | 297 张 | 参照模型每个错例一张 PNG |
| `summary.csv` | 3 | 三套方案的验证汇总 |
| `reference_config.json` | – | 参照配置、数据指纹、划分、软件与代码版本 |

## 3　列含义（`predictions_*.csv`）

| 列 | 含义 |
|---|---|
| `val_index` | 验证集中的行号（0–1999），与 `errors.json`、混淆矩阵的行序一致 |
| `global_train_index` | 官方 `train-images-idx3-ubyte.gz` 解码后数组的行号（0–59999） |
| `image_offset` / `label_offset` | 解码缓冲区的字节偏移：图像 `16 + 784×index`，标签 `8 + index` |
| `class_id` / `class_name` | 真实类别编号与名称 |
| `predicted_id` / `predicted_name` | 预测类别编号与名称 |
| `correct` | 是否分类正确 |
| `score_top1` | SVC 判决函数最大值（该类的相对置信度，非概率） |
| `score_margin` | 最高分与次高分之差；越小说明两类越接近 |

`images_hog_reference/` 的命名规则：`val{val_index}_g{global_train_index}_true{真实}_pred{预测}.png`。

## 4　定位与读取

```python
import sys; sys.path.insert(0, "lab2/svm_project")
from data import read_idx
import pandas as pd

df = pd.read_csv("lab2/handoff/task3_reference_C/predictions_hog_reference.csv",
                 encoding="utf-8-sig")
X = read_idx("lab2/svm_project/datasets/fashion/train-images-idx3-ubyte.gz")  # 60000×28×28
y = read_idx("lab2/svm_project/datasets/fashion/train-labels-idx1-ubyte.gz")

row = df[~df.correct].iloc[0]
image, label = X[row.global_train_index], y[row.global_train_index]   # 28×28 uint8
assert label == row.class_id
```

行号由固定种子重放抽样过程重建，并与 `svm_project/results/task3/indices.npz` 的 `val` 逐元素比对通过（`export_handoff.py:rebuild_split`），因此可与官方原始文件一一对应。

## 5　给组长：两组易混类别

按提交规范，两组类别由组长依据参照模型的双向错分总数确定。这里只提供取数口径，不预设结论：

```python
import pandas as pd
df = pd.read_csv("lab2/handoff/task3_reference_C/errors_hog_reference.csv", encoding="utf-8-sig")
pair = df.groupby(["class_name", "predicted_name"]).size().sort_values(ascending=False)
print(pair.head(10))
```

双向比例的分母分别是两个方向的真实类别样本数（每类验证集 200 张），可用 `df.class_name.value_counts()` 或 `per_class_validation.csv` 的 `support` 核对。选图可直接用 `images_hog_reference/`，或按 `val_index` 从 `predictions_*.csv` 反查。

事实层面的提示（仅数值，供选类时参考）：参照模型错分最集中的是 Shirt（F1 0.606，召回 0.585），其次是 Coat（F1 0.749）与 T-shirt/top（F1 0.801）；`selected` 提升最大的也是 Pullover、Coat、Shirt 这组上装。

## 6　给 D：策略对照接口

- 参照固定为 `hog_reference`（HOG + linear + `C=1`，1,296 维）；策略实验在同一验证集、同一 2,000 条样本上做前后对照，指标沿用 Accuracy、Macro-F1 与逐类 F1。
- 已有的三份配置在 `svm_project/results/task3/selected_config.json` 的 `models` 下（`baseline` / `hog_reference` / `selected`），`refit` 会按该记录重训，不需要再改 `config.py`。
- 若策略建在 `selected` 之上，前后对照请同时报「相对 `selected`」与「相对 `hog_reference`」两个差，避免把搜索收益算进策略收益。
- C 未改 `main.py`、`tasks/task3.py`；本目录由独立脚本 `lab2/report/task3/baseline/tools/export_handoff.py` 生成，不参与主流程。需要改动 Task 3 入口时按分工由 D 处理。
- 数据一致性：沿用 `svm_project/datasets/fashion` 同一目录即可，指纹不符时 `refit` 会直接拒绝。

## 7　再生成

```powershell
cd lab2
./svm_project/.venv/Scripts/python.exe report/task3/baseline/tools/export_handoff.py
```

脚本会重新拟合三个模型、校验验证分数与 `selected_config.json` 完全一致、重放划分索引并断言与 `indices.npz` 相同，然后覆盖本目录内容。生成时间与 git 提交号记录在 `reference_config.json`。
