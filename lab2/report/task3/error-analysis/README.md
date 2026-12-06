# Task 3：服装验证集错例分析

在 2,000 张验证图像中，固定参照模型共错分 297 张，其中 **T-shirt/top ↔ Shirt** 和 **Pullover ↔ Shirt** 两组共 99 次，占全部错分的三分之一。两组都涉及 Shirt；200 张真实 Shirt 中只有 117 张被正确识别，召回率为 58.5%。这两组作为后续策略前后对照的固定观察对象。

分析基于 C 提供的 `hog_reference`（HOG，1,296 维，线性 SVM，`C=1`）。沿用种子 42 的固定划分，每类验证样本 200 张。参照模型验证 Accuracy 为 85.15%，Macro-F1 为 0.850685。HOG 设置、数据来源、运行环境和指纹见[参照配置](../baseline/results/reference_config.json)；基线和选参结果见[服装基础实验](../baseline/README.md)。本节直接统计验证预测，未重新训练模型，也未使用测试集。

## 混淆矩阵与两组易混类别

图中行是真实类别，列是预测类别。格内数字为样本数，颜色按真实类别归一化，空白表示 0。选类时先加总两个方向的错分次数，再取前两组。两个方向的比例分别以各自的真实类别样本数为分母。

![固定参照模型的验证集混淆矩阵，标出了两组最常混淆的类别](validation_confusion_matrix.png)

| 类别 A ↔ B | A→B | B→A | 双向合计 |
| --- | ---: | ---: | ---: |
| T-shirt/top（0）↔ Shirt（6） | 28 次（14.0%） | 27 次（13.5%） | **55 次** |
| Pullover（2）↔ Shirt（6） | 20 次（10.0%） | 24 次（12.0%） | **44 次** |

可编辑数据：[10×10 原始计数](validation_confusion_counts.csv) · [两组双向错分](validation_confusion_pairs.csv)。

## 样例与可能的错分原因

图中每个方向取验证顺序中的前两张错例，每张附真实类别、预测类别、验证集行号（`val`）和官方训练文件行号（`train`）。以下解释来自这些样例中的可见特征。

![两组类别各四张验证错例，标注真实类别、预测类别和样本行号](validation_error_examples.png)

**T-shirt/top ↔ Shirt。**`val0017` 的 T-shirt/top 和 `val0012` 的 Shirt 都呈现短袖与相近的肩部轮廓。`val0035` 有较长的衣身和圆弧下摆，而 `val0047` 的 Shirt 正面线条简单，从图中也看不到清晰的门襟。几个样例的胸前纹理差异很大，但从 28×28 灰度图上，领口、门襟等细节很难稳定辨认。按局部边缘方向描述图像的 HOG 可能会保留相近的肩线和衣身边缘，而较难将细小的领口或开襟形态区分开。

**Pullover ↔ Shirt。**`val0026`、`val0119` 的套衫和 `val0040`、`val0224` 的衬衫都呈现长袖和相近的躯干外轮廓。`val0040` 正面有一列较弱的点状变化，可能是门襟或扣位；`val0224` 正面则较暗，能辨认的内部细节有限。当内部线索很弱时，长袖、肩线和衣身边缘在两类中的相似性，可能使 HOG 特征难以区分这两类。

## 给 D 的对照口径

- 前后比较用同一批验证样本和上表固定的两组类别。保留相同核、`C` 等非策略条件，并分别报告四个方向的错分次数和比例。
- 在双向错分之外，同时报告整体 Accuracy、Macro-F1 和逐类结果。参照模型也把 21 张 Shirt 判成 Coat，可检查改进后是否出现「原目标错分减少，但更多样本被判成第三类」的情况。
- 领口及衣身中部是否需要更细的局部信息，可作为验证假设。是否采用由完整验证结果决定。以上八张为验证错例，正式测试错例由 D 在方案锁定后另行整理。

## 复现与追溯

预测来自 [C 的交接摘要](../../../handoff/task3_reference_C/README.md)中记录的模型，C 材料已在 `de027fe` 合入主分支。使用本地交接包中的 `predictions_hog_reference.csv`，或按[C 的复现步骤](../baseline/README.md)生成该表。该文件每行一张验证图；用 `class_id` 作行、`predicted_id` 作列统计即可重建计数矩阵。完整逐样本预测仍随本地交接包保管。

在仓库根目录运行以下代码，可核对矩阵、样本数和最高的两个双向错分对。选图时按 `val_index` 升序，在每个方向取前两行，再用 `global_train_index` 回查 Fashion-MNIST 官方训练图像。八张样图的官方记录均核对过标签。

```python
from itertools import combinations

import pandas as pd

pred = pd.read_csv("lab2/.local/task3_reference_C/predictions_hog_reference.csv")
matrix = pd.crosstab(pred["class_id"], pred["predicted_id"])
matrix = matrix.reindex(index=range(10), columns=range(10), fill_value=0)
print(matrix)
assert len(pred) == 2000 and (matrix.sum(axis=1) == 200).all()
top_pairs = sorted(
    combinations(range(10), 2),
    key=lambda pair: (-(matrix.loc[pair[0], pair[1]] + matrix.loc[pair[1], pair[0]]), *pair),
)[:2]
for a, b in top_pairs:
    print(a, b, matrix.loc[a, b], matrix.loc[b, a])
```
