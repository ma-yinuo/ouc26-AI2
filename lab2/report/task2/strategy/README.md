# Task 2 数字策略与验证选参

## 复现信息

- 数据：sklearn.datasets.load_digits()，按类别分层，种子 42；训练 1,077 张、验证 360 张、测试 360 张。
- 数据指纹：00b3aab1cf082d494d0ba96cf41f6b9c0c3ab9beece2f9f15bbf38319ac960fa
- 命令（在 lab2/svm_project 目录运行）：python main.py --task 2 --stage validate --output results/task2_B
- A 的错例和基线背景：见 [Task 1 报告](../../task1/README.md)。
- A 的固定条件对照：见 [规定对照报告](../required-comparisons/README.md)。

## 参数搜索

39 个候选以验证 Macro-F1 选择，最高者为 RBF、C=10、gamma=0.01、标准化、无 PCA。Accuracy 为 0.994444，Macro-F1 为 0.994400，特征维数 64。逐候选结果见 [validation-param-search.csv](validation-param-search.csv)。

该结果是验证候选，不等同于组长锁定的最终配置。固定条件对照单独保存在 A 提交的规定对照表中。

## 自主策略：小角度旋转增广

A 的错例分析指出 5→7/9、8/6→4、9→1，并观察到倾斜、断笔和粘连。针对倾斜形变，对训练集中每张 8×8 图像生成 -10°、+10° 两个旋转样本；验证图像不做变换。比较时两侧使用相同线性 SVM（C=1）、相同训练/验证划分和种子。

| 方案 | Accuracy | Macro-F1 | 拟合与增广耗时 | A 关注错分合计 |
|---|---:|---:|---:|---:|
| D0 基线 | 0.986111 | 0.986101 | 0.020301 秒 | 5 |
| 训练集 ±10° 增广 | 0.966667 | 0.966734 | 0.143944 秒 | 0 |

增广后五种目标错分均降至 0，但 Accuracy 下降 1.94 个百分点、Macro-F1 下降约 0.01937，耗时增加约 0.124 秒（约为基线的 7.09 倍）。因此该策略减少了指定错分，但整体验证表现不如 D0；如需选用最终模型，应依据整体验证 Macro-F1 和组长确认，不应只看目标错分计数。详细指标和错分计数见 [validation-strategy-comparison.csv](validation-strategy-comparison.csv)。

## 正式测试

test-baseline-vs-final.csv 已准备好表结构；待组长锁定最终方案后，在相同输出目录依次运行 refit、test，再填写基线与最终模型的测试指标、重训耗时和提交号。测试集不用于选参。
