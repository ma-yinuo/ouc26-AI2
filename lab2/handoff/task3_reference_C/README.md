# Task 3 验证参照交接（C → 组长、D）

本轮只使用验证集。组长分析错例、D 做自主策略前后对照时，使用固定参照 `hog_reference`（HOG + 线性 SVM，`C=1`）。该模型的验证 Accuracy 为 85.15%，Macro-F1 为 0.850685，2,000 张验证图中错分 297 张。参照设置与数据指纹见[配置](../../report/task3/baseline/results/reference_config.json)；像素基线及 HOG `C=0.1` 的结果见[验证汇总表](../../report/task3/baseline/results/reference_summary.csv)。

## 两组易混类别

先把 A→B 和 B→A 的错分次数相加，再按双向总数取前两组。两个方向的比例分别用 A、B 在**完整验证集**里的真实样本数作分母。本实验每类 200 张。以下统计只用于定位验证集错例，正式测试由 D 在方案锁定后进行。

| 类别 A ↔ B | A→B | B→A | 双向合计 |
| --- | ---: | ---: | ---: |
| T-shirt/top（0）↔ Shirt（6） | 28 次（14.0%） | 27 次（13.5%） | 55 次 |
| Pullover（2）↔ Shirt（6） | 20 次（10.0%） | 24 次（12.0%） | 44 次 |

每个方向各保留一个可回查的样例：[T-shirt/top→Shirt](images_hog_reference/val0017_g04960_true0_pred6.png)、[Shirt→T-shirt/top](images_hog_reference/val0012_g03456_true6_pred0.png)、[Pullover→Shirt](images_hog_reference/val0026_g22875_true2_pred6.png)、[Shirt→Pullover](images_hog_reference/val0040_g43969_true6_pred2.png)。文件名中的 `val` 为验证集行号，`g` 为官方训练文件解码后的样本行号。图片中的 `T` 是真实类别，`P` 是预测类别。错分原因由组长根据样例补充；D 比较改进前后时固定这两组类别。

## 本地完整交接包和统计复现

完整逐样本预测、错例索引和 297 张参照错例图单独交接，本目录只保留摘要和精选图。按[基础实验报告的复现步骤](../../report/task3/baseline/README.md)导出后，本地文件默认在 `lab2/.local/task3_reference_C/`。组长若拿到原始交接 ZIP，可将其中的 `task3_reference_C` 目录解压到 `lab2/.local/`，直接复用原始结果。

以下示例从仓库根目录运行，读取完整预测表。混淆矩阵的行是真实类别，列是预测类别：

```python
from itertools import combinations

import pandas as pd

predictions = pd.read_csv(
    "lab2/.local/task3_reference_C/predictions_hog_reference.csv"
)
classes = sorted(predictions["class_id"].unique())
counts = pd.crosstab(predictions["class_id"], predictions["predicted_id"])
counts = counts.reindex(index=classes, columns=classes, fill_value=0)
support = counts.sum(axis=1)

pairs = sorted(
    combinations(classes, 2),
    key=lambda pair: (-(counts.loc[pair[0], pair[1]] + counts.loc[pair[1], pair[0]]), *pair),
)
for a, b in pairs[:2]:
    ab, ba = counts.loc[a, b], counts.loc[b, a]
    print(f"{a}↔{b}: {ab + ba} 次；{a}→{b} {ab} ({ab / support[a]:.1%})；"
          f"{b}→{a} {ba} ({ba / support[b]:.1%})")
```
