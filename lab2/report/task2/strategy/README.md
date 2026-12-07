# Task 2 数字策略与验证选参

## 复现信息

- 数据：sklearn.datasets.load_digits()，按类别分层，种子 42；训练 1,077 张、验证 360 张、测试 360 张。
- 数据指纹：00b3aab1cf082d494d0ba96cf41f6b9c0c3ab9beece2f9f15bbf38319ac960fa
- 代码提交号：8cf2b18（分支 `lab2B`，「完成 Task 2 数字策略验证与参数搜索」），refit 与 test 均在提交后运行。
- 环境：Python 3.13.7、scikit-learn 1.9.0、numpy 2.1.2、pandas 2.3.2、joblib 1.6.0，Windows 11。
- 命令（在 `lab2/svm_project` 目录按顺序运行，输出目录三个阶段保持一致）：

```bash
python main.py --task 2 --stage validate --output results/task2_B
python main.py --task 2 --stage refit    --output results/task2_B
python main.py --task 2 --stage test     --output results/task2_B
```

- A 的错例和基线背景：见 [Task 1 报告](../../task1/README.md)。
- A 的规定对照（D0–D3）：见 [规定对照报告](../required-comparisons/README.md)。

本目录三份结果表按阶段和用途分开，不混用：

| 表 | 阶段 | 用途 |
| --- | --- | --- |
| [validation-param-search.csv](validation-param-search.csv) | 验证 | 39 个参数组合的选参依据 |
| [validation-strategy-comparison.csv](validation-strategy-comparison.csv) | 验证 | 自主策略（±10° 增广）与 D0 的同条件对照 |
| [test-baseline-vs-final.csv](test-baseline-vs-final.csv) | 正式测试 | D0 基线与搜索冠军的最终对照 |

## 参数搜索

39 个候选以验证 Macro-F1 选择，最高者为 RBF、C=10、gamma=0.01、标准化、无 PCA。Accuracy 为 0.994444，Macro-F1 为 0.994400，特征维数 64。逐候选结果见 [validation-param-search.csv](validation-param-search.csv)。

选择规则在验证前固定：`max validation macro_f1`，平分取候选列表中最先出现者，不使用测试结果或耗时破平局。按此规则锁定的方案即「搜索冠军」，经组长确认后作为正式测试的最终模型。

### 与固定条件对照的边界（D1）

A 的规定对照里，D1 是把线性核换成 RBF、其余条件不变（C=1、无标准化、gamma 取 `1/(64·var)` ≈ 4.30e-4）。它的验证成绩为 Accuracy 0.997222、Macro-F1 0.997217，比搜索冠军高 0.28 个百分点，也就是 360 张验证样本中多对 1 张。

这个结果按组长裁定处理，不改变锁定方案：

- D1 的 gamma 由训练集方差一次性算出，不在搜索网格 `{scale, 0.01, 0.1}` 内，因此它不是搜索候选，而是「只改核函数」的单变量对照；
- 选参规则在看结果之前已经固定，验证集上 1 张样本的差异不足以推翻规则去改选另一个配置，否则等于用验证集反向挑模型；
- 因此 D1 作为规定对照结果保留在 A 的对照表中，本报告如实引用，不用它替换最终模型，也不对 D1 单独跑正式测试（测试集只评价锁定方案）。

D1 的意义在于说明：**换用 RBF 核本身就是这批数字数据上最大的单项收益**，搜索冠军是在此基础上的进一步调参，两者不是互斥关系。

## 自主策略：小角度旋转增广

A 的错例分析指出 5→7/9、8/6→4、9→1，并观察到倾斜、断笔和粘连。针对倾斜形变，对训练集中每张 8×8 图像生成 -10°、+10° 两个旋转样本（训练集从 1,077 张扩到 3,231 张）；验证图像不做变换。比较时两侧使用相同线性 SVM（C=1）、相同训练/验证划分和种子 42，只改「是否增广」一个条件。

| 方案 | Accuracy | Macro-F1 | 拟合与增广耗时 | A 关注错分合计 |
|---|---:|---:|---:|---:|
| D0 基线 | 0.986111 | 0.986101 | 0.020301 秒 | 5 |
| 训练集 ±10° 增广 | 0.966667 | 0.966734 | 0.143944 秒 | 0 |

**在 360 张验证集上，总体准确率从 98.61% 降至 96.67%，下降 1.94 个百分点；Macro-F1 从 0.9861 降至 0.9667，下降约 0.0194；耗时从 0.0203 秒增至 0.1439 秒（约 7.09 倍）。**

增广后五种目标错分均降至 0，说明「旋转样本」确实对上了 A 指出的倾斜字形；但代价是整体退步，训练集被旋转样本主导后，未旋转的验证图像反而不在模型最熟悉的分布上。按组长要求，该对照**保留在报告中**，作为反例：只盯住指定错例的定向改进，可能换来整体指标下降。它不参与最终模型选择。详细指标和错分计数见 [validation-strategy-comparison.csv](validation-strategy-comparison.csv)。

## 正式测试

最终模型与基线都在「训练集 + 验证集」共 1,437 张上重训，只在保留的 360 张测试集上预测一次；测试阶段不拟合、不调参，测试结果没有参与任何选择。结果见 [test-baseline-vs-final.csv](test-baseline-vs-final.csv)。

| 模型 | 配置 | Accuracy | Macro-F1 | 错误数 | 重训耗时 |
| --- | --- | ---: | ---: | ---: | ---: |
| D0 基线 | 线性 SVM，C=1，原始 64 维像素 | 0.977778（352/360） | 0.977476 | 8 | 0.034459 秒 |
| 搜索冠军（最终） | RBF，C=10，gamma=0.01，标准化，无 PCA，64 维 | 0.983333（354/360） | 0.983242 | 6 | 0.052449 秒 |
| 差值 | 同一测试集、同一划分、种子 42 | +0.005556 | +0.005765 | −2 | +0.017990 秒 |

- **精度**：最终模型比基线多对 2 张，Accuracy 提升 0.56 个百分点，Macro-F1 提升 0.0058。增益主要来自 8→1 的错分由 3 次降到 1 次；同时新增 1→4、4→7、8→4、9→6、9→7 各 1 次，净减 2 次。
- **代价**：重训耗时从 0.0345 秒升到 0.0524 秒，多 0.018 秒（约 1.52 倍）；两个模型特征维数同为 64，预测阶段只是核函数由线性换成 RBF，输入维度未变。这个量级的开销在课程实验和实际批量预测中都可以接受。
- **与验证阶段的落差**：验证集上冠军领先 0.83 个百分点，测试集上只领先 0.56 个百分点，方向一致但幅度收缩，属小样本（360 张，1 张 = 0.28 个百分点）下的正常波动，不影响结论。
- **逐类表现**：基线最弱的是 8（召回 0.8857）和 1（0.9444）；最终模型把 8 的召回提到 0.9429、1 提到 0.9722，仍偏弱的是 9（0.9444）和 8（0.9429）。完整分类报告见 [baseline_test_classification_report.txt](baseline_test_classification_report.txt) 与 [selected_test_classification_report.txt](selected_test_classification_report.txt)，混淆矩阵见 [baseline_test_confusion_matrix.png](baseline_test_confusion_matrix.png)、[selected_test_confusion_matrix.png](selected_test_confusion_matrix.png)（按真实类别行归一化，横轴为预测类别；图标题 `baseline_test` / `selected_test` 分别对应基线 D0 与最终模型），对应的原始计数 CSV 见 [baseline_test_confusion_counts.csv](baseline_test_confusion_counts.csv) 与 [selected_test_confusion_counts.csv](selected_test_confusion_counts.csv)（真实类别为行、预测类别为列，数值为次数）。

**结论**：正式测试支持采用搜索冠军。它以约 1.5 倍的训练耗时换来测试集 0.56 个百分点的准确率提升，收益为正但幅度有限；±10° 增广的对照则说明盲目加增广会伤害整体指标，两者一并保留在报告中。
