# Task 1 手写数字基线

## 1. 实验环境与复现
*   **运行设备**：Windows 11 家庭中文版, Dell Inspiron 15 3511, Intel Core i5-1135G7
*   **软件版本**：Python 3.14, scikit-learn 1.9.1, numpy 2.5.5
*   **复现命令**：`python main.py --task 1 --stage validate --output results/task1_A`
*   **数据来源**：`sklearn.datasets.load_digits()`
*   **划分与随机种子**：按类别分层划分，随机种子 42。训练集 1077 张，验证集 360 张，测试集 360 张。

## 2. 验证结果
*   **模型参数**：线性核 SVM (`kernel=linear`, `C=1`)，特征维数 64。
*   **指标**：Accuracy = 98.61%，Macro-F1 = 0.9861。
*   **数据样例与分布**：见 [samples.png](samples.png) 和 [data_counts.csv](data_counts.csv)。
*   **验证成绩表**：见 [validation.csv](validation.csv)。

## 3. 混淆矩阵与错例分析
*   **混淆矩阵**：见 [confusion_matrix.png](confusion_matrix.png)（具体计数见 [confusion_counts.csv](confusion_counts.csv)）。
*   **错例展示**：见 [errors.png](errors.png)。
*   **错分原因**：模型最容易把 **5 误认为 7/9**，以及把 **8/6 误认为 4**，把 **9 误认为 1**。从错例图可以看出，手写笔迹的局部断裂（如 8 未闭合）、严重的倾斜形变（如 9 写得像 1）、以及笔画粘连（如 5 写成连笔像 9）是导致错分的主要原因。