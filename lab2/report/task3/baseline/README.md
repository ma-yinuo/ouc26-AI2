# Task 3 服装分类：基础对照、验证选参与参照方案（成员 C）

本目录是成员 C 的提交，对应 Task 3 的基础实验部分：记录服装数据的来源与类别、完成「固定划分 + 线性核 + `C=1`」的像素/HOG 对照、给出验证集选参表，并复核 Task 2 中可用于服装的候选方法（标准化、PCA、RBF）。**不包含**自主策略（D）与错例原因分析（组长）。

## 0　结论速览

| 项目                    | 结果                                                                                                                                                |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| 参照模型（`hog_reference`） | HOG + linear + `C=1`，1,296 维，验证 Accuracy 0.8515 / Macro-F1 0.8507                                                                                 |
| 固定对照结论                | 同划分、同核、同 `C=1` 下，HOG 比原始像素 Accuracy +2.90 个百分点、Macro-F1 +2.77 个百分点；拟合耗时 8.91s vs 3.11s                                                            |
| 验证选参最优（`selected`）    | HOG + linear + `C=0.1`，验证 Accuracy 0.8775 / Macro-F1 0.8768（比 `C=1` 再 +2.61 个百分点 Macro-F1）                                                        |
| Task 2 方法迁移           | 像素→标准化→PCA(95%, 241 维)→RBF，`C=10, gamma="scale"` 达 Macro-F1 0.8672，比像素基线 +4.42 个百分点，但仍低于 HOG `C=0.1`（−0.96 个百分点）；`gamma=0.01` 明显退化（0.7766–0.7903） |
| 数据指纹                  | `32810c6e45c28c8487d9717aac075f6674d0063ee68453fc2943f129d7a8e443`                                                                                |
| 阶段边界                  | 只运行 `validate`；未运行 `refit`/`test`，测试集未参与任何选择                                                                                                      |

## 1　数据来源、类别与固定划分

数据为 **Fashion-MNIST**（Zalando Research 官方仓库 <https://github.com/zalandoresearch/fashion-mnist>），28×28 灰度、10 类、官方训练 60,000 张 / 测试 10,000 张。本地使用官方四个 IDX.gz 原始文件，SHA-256 与官方仓库 `data/fashion` 下的同名文件逐一核对一致（见 `results/reference_config.json` 的 `data.files_sha256`）：

| 文件                           | SHA-256                                                            |
| ---------------------------- | ------------------------------------------------------------------ |
| `train-images-idx3-ubyte.gz` | `3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84` |
| `train-labels-idx1-ubyte.gz` | `a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845` |
| `t10k-images-idx3-ubyte.gz`  | `346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073` |
| `t10k-labels-idx1-ubyte.gz`  | `67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5` |

类别编号与名称为：0 T-shirt/top、1 Trouser、2 Pullover、3 Dress、4 Coat、5 Sandal、6 Shirt、7 Sneaker、8 Bag、9 Ankle boot。

划分按种子 42 固定：从官方训练集每类等量抽 1,000 张（共 10,000 张开发集），按 8∶2 分层得到 **8,000 训练 / 2,000 验证**；从官方测试集每类抽 200 张作为 **2,000 测试**（本轮未使用）。所有候选共用同一批样本，逐类数量见 [`results/data_counts.csv`](results/data_counts.csv)，10 类样例见 [`figures/samples.png`](figures/samples.png)。

整体数据指纹（图像、标签、训练/验证/测试行号共同参与 SHA-256）为 `32810c6e…a8e443`，写入 `results/reference_config.json` 与 `svm_project/results/task3/selected_config.json`。`refit` 阶段会用该指纹拒绝不一致的数据，因此 D 重训时应沿用同一 `datasets/fashion` 目录。

## 2　特征与参照方案

像素与 HOG 共用同一预处理：先除以 255 归一化到 [0,1]，再分支。

| 特征   | 维度    | 说明                                                   |
| ---- | ----- | ---------------------------------------------------- |
| 原始像素 | 784   | 28×28 展平                                             |
| HOG  | 1,296 | 9 个方向 bin，4×4 像素单元（7×7 单元），2×2 单元块（6×6 块），L2-Hys 归一化 |

两者都接线性 SVC：`kernel="linear"`，固定对照阶段统一 `C=1`，不做标准化、不做 PCA，因此两组只差特征本身。HOG 参数记录在 `pipeline_settings.hog`，`refit` 会读取该记录而不是当前的 `config.py` 默认值。

## 3　固定特征对照（`C=1`）

命令 `python main.py --task 3 --stage validate --download` 产出 [`results/feature_comparison.csv`](results/feature_comparison.csv)。

| 特征           | 核      | C | 维度    | Accuracy    | Macro-F1    | 拟合耗时(s) |
| ------------ | ------ | - | ----- | ----------- | ----------- | ------- |
| 原始像素         | linear | 1 | 784   | 0.8225      | 0.8230      | 3.11    |
| HOG          | linear | 1 | 1,296 | 0.8515      | 0.8507      | 8.91    |
| 差值（HOG − 像素） |        |   | +512  | **+0.0290** | **+0.0277** | +5.80   |

![固定特征对照](figures/feature_comparison.png)

在完全相同的训练/验证样本上，仅把输入从像素换成 HOG，Macro-F1 从 0.8230 升到 0.8507。收益集中在两类证据上：一是像素特征对平移和小幅形变敏感，服装主体在画面中的位置、宽窄一变，784 维上的欧氏距离就明显改变；二是 HOG 以 4×4 单元统计梯度方向直方图并做块内归一化，对亮度差和局部边缘位置更稳健，因此袖口、裤缝、鞋底这类细长轮廓的方向结构被保留下来。

代价是特征维数增加 65%、拟合耗时约为像素的 2.9 倍。计时按课程口径统计「特征处理 + 拟合」，HOG 的逐张计算在 Pipeline 内随 `fit` 一起执行，已包含在 `fit_seconds` 中，因此两组耗时可直接比较。

## 4　验证集选参（6 组）

固定对照之外，对两种特征分别尝试 `C ∈ {0.1, 1, 10}`，共 6 组候选，全部在同一训练集拟合、同一验证集评价，按验证 Macro-F1 选优、平分取先列出者（[`results/search_validation.csv`](results/search_validation.csv)、[`figures/parameter_search.png`](figures/parameter_search.png)）。

| # | 特征      | 核          | C       | 维度        | Accuracy   | Macro-F1   | 拟合耗时(s)  |
| - | ------- | ---------- | ------- | --------- | ---------- | ---------- | -------- |
| 1 | 像素      | linear     | 1       | 784       | 0.8225     | 0.8230     | 3.11     |
| 2 | HOG     | linear     | 1       | 1,296     | 0.8515     | 0.8507     | 8.91     |
| 3 | 像素      | linear     | 0.1     | 784       | 0.8430     | 0.8427     | 2.67     |
| 4 | 像素      | linear     | 10      | 784       | 0.8105     | 0.8109     | 4.67     |
| 5 | **HOG** | **linear** | **0.1** | **1,296** | **0.8775** | **0.8768** | **8.65** |
| 6 | HOG     | linear     | 10      | 1,296     | 0.8365     | 0.8349     | 9.23     |

在这次划分和搜索范围内，像素和 HOG 都在 `C=0.1` 时取得最高的验证 Macro-F1。HOG 从 `C=1` 改为 `C=0.1` 后，Macro-F1 提高 2.61 个百分点，两次实测训练耗时接近（8.65s 和 8.91s）。

因此 **`selected` = HOG + linear + C=0.1**（验证 0.8775 / 0.8768），**`hog_reference` = HOG + linear + C=1**（固定对照中的 HOG 方案，不依赖搜索）。参照方案之所以取后者而不是 `selected`，是为了让组长做错例分析、D 做策略前后对照时有一个「不随搜索浮动」的共同基准；`selected` 作为更强的一档同时在交接材料中给出，D 若把策略建在它之上，也可直接对比。

## 5　Task 2 方法迁移到服装的验证

Task 2 在数字上验证过的三项手段是：RBF 核、标准化、PCA 降维。为确认它们是否适用于服装，另起一个独立结果目录运行扩展候选（`--extended`，不与基础选参混在一张表里归因）：

```powershell
python main.py --task 3 --stage validate --extended --output results/task3_extended
```

扩展组固定「像素 → StandardScaler → PCA(95%) → RBF」，只变 `C ∈ {1,10}`、`gamma ∈ {scale, 0.01}`，新增 4 组，加上原有 6 组共 10 组（[`results/extended_validation.csv`](results/extended_validation.csv)）。

| 特征     | 核      | C   | gamma | 标准化 | PCA | 维度    | Accuracy   | Macro-F1   | 拟合耗时(s) |
| ------ | ------ | --- | ----- | --- | --- | ----- | ---------- | ---------- | ------- |
| 像素     | RBF    | 1   | scale | 是   | 95% | 241   | 0.8585     | 0.8579     | 12.66   |
| 像素     | RBF    | 1   | 0.01  | 是   | 95% | 241   | 0.7685     | 0.7766     | 22.94   |
| 像素     | RBF    | 10  | scale | 是   | 95% | 241   | **0.8670** | **0.8672** | 13.11   |
| 像素     | RBF    | 10  | 0.01  | 是   | 95% | 241   | 0.7830     | 0.7903     | 8.65    |
| 对照：HOG | linear | 1   | –     | 否   | –   | 1,296 | 0.8515     | 0.8507     | 8.49    |
| 对照：HOG | linear | 0.1 | –     | 否   | –   | 1,296 | 0.8775     | 0.8768     | 9.04    |

![Task 2 方法的服装验证](figures/method_candidates.png)

结论分三点：

1. **标准化 + PCA + RBF 确实能救回像素特征。** 像素线性基线只有 0.8230，接上这套流程后升到 0.8672（+4.42 个百分点），特征维数反而从 784 降到 241。
2. **但仍不足以超过 HOG。** 最好的 RBF 组合比 HOG `C=1` 高 1.65 个百分点，却比 HOG `C=0.1` 低 0.96 个百分点；也就是说，在同等调参努力下，方向梯度特征比「像素 + 核技巧」更适合服装轮廓。
3. **这四组实验对 `gamma` 较敏感。** `gamma="scale"` 按 SVC 实际接收的训练特征计算，即 `1 / (特征维数 × PCA 输出的整体方差)`。在相同划分上复核，PCA 后为 241 维，整体方差约为 3.09，对应 `gamma≈0.00134`。设为 `0.01` 后 RBF 核更窄，两组验证 Macro-F1 都下降。耗时随 `C` 而异：`C=1` 时由 12.66s 升至 22.94s，`C=10` 时由 13.11s 降至 8.65s。

PCA 只在新训练集上拟合、`gamma="scale"` 由训练数据计算，验证集只用于打分，符合实验规范。扩展候选的两行 HOG 对照与基础运行分数完全一致，说明两次运行共用同一划分与样本（耗时因机器负载不同，不作比较）。

## 6　逐类表现

三套方案的验证集逐类 F1（support 均为 200，完整 Precision/Recall/F1 见 [`results/per_class_validation.csv`](results/per_class_validation.csv)）：

| 类别          | 像素 `C=1` | HOG `C=1` | HOG `C=0.1` |
| ----------- | -------- | --------- | ----------- |
| T-shirt/top | 0.734    | 0.801     | 0.826       |
| Trouser     | 0.960    | 0.982     | 0.980       |
| Pullover    | 0.716    | 0.790     | 0.832       |
| Dress       | 0.833    | 0.851     | 0.879       |
| Coat        | 0.724    | 0.749     | 0.796       |
| Sandal      | 0.901    | 0.923     | 0.946       |
| Shirt       | 0.592    | 0.606     | 0.660       |
| Sneaker     | 0.892    | 0.901     | 0.927       |
| Bag         | 0.946    | 0.975     | 0.978       |
| Ankle boot  | 0.932    | 0.929     | 0.944       |

![逐类 F1](figures/per_class_f1.png)

HOG 的收益主要落在上装与外套一类（T-shirt、Pullover、Coat、Dress），Trouser、Bag、Sneaker 本来就好，提升有限。**Shirt 在三套方案里都最差（F1 0.59–0.66）**，且 `C=0.1` 相对 `C=1` 的主要增量也来自 Pullover、Coat、Shirt 这组上装。这里只陈述数值，两组易混类别由组长按参照模型的双向错分总数确定并列图解释，避免与 `../error-analysis/` 重复。

## 7　向组长与 D 的交接

仓库保留[参照配置](results/reference_config.json)、[验证汇总](results/reference_summary.csv)和[交接摘要](../../../handoff/task3_reference_C/README.md)。完整逐样本预测和 297 张参照错例图通过本地交接包供组长和 D 使用，默认再生成到 `lab2/.local/task3_reference_C/`。

**给组长。** 以 `hog_reference` 的验证预测为准，把两个方向的错分次数相加后排序，取前两组。比例以各方向的真实类别验证样本数为分母，本次每类均为 200 张。统计示例、计数和代表性样例见交接摘要。

**给 D。** 策略前后沿用固定参照 `hog_reference`（HOG + linear + `C=1`，1,296 维）、同一验证划分及同两组易混类别。另有 `selected`（HOG + linear + `C=0.1`）可作为额外对照；报告时单独标明参照方案。Task 3 主入口仍由 D 负责接入自主策略。

## 8　复现

环境与数据准备（在 `lab2/svm_project` 下执行，Python 3.13.14）：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py --task 3 --stage validate --download
```

数据也可用本地目录（以下相对路径从 `lab2/svm_project` 出发）：

```powershell
python main.py --task 3 --stage validate --data-dir "../fashion-mnist-master/data/fashion"
```

Task 2 方法迁移（独立目录，避免与基础选参混在一起归因）：

```powershell
python main.py --task 3 --stage validate --extended --output results/task3_extended
```

使用本地数据时，扩展命令同样加上 `--data-dir "../fashion-mnist-master/data/fashion"`。完成基础和扩展验证后，在 `lab2` 下依次执行：

```
./svm_project/.venv/Scripts/python.exe report/task3/baseline/tools/export_handoff.py
./svm_project/.venv/Scripts/python.exe report/task3/baseline/tools/make_selection_table.py
./svm_project/.venv/Scripts/python.exe report/task3/baseline/tools/make_figures.py
```

如果没有把数据下载到默认位置，给 `export_handoff.py` 加 `--data-dir "fashion-mnist-master/data/fashion"`（此处从 `lab2` 出发）。脚本核对数据指纹和验证索引，重新拟合三个验证模型，并核对 `selected` 的验证准确率与原记录一致。完整交接文件写入本地忽略目录，报告汇总表写入本目录的 `results/`。

运行设备与版本：Windows 11（10.0.26200），Intel64 Family 6 Model 183（普通笔记本 CPU，无 GPU）；Python 3.13.14、numpy 2.5.5、scikit-learn 1.9.1、scikit-image 0.26.0、matplotlib 3.11.2。代码基线提交 `a38cb19`（本目录新增文件未提交，由本人另行推送）。

## 9　目录内容与边界

```text
report/task3/baseline/
├── README.md                       # 本文
├── results/
│   ├── feature_comparison.csv      # 固定对照（C=1，2 行）
│   ├── search_validation.csv       # 验证选参原始输出（6 组）
│   ├── extended_validation.csv     # Task 2 方法迁移原始输出（10 组）
│   ├── selection_table.csv         # 选参汇总表（10 行，标注 selected / reference）
│   ├── data_counts.csv             # 三个划分的逐类数量
│   ├── per_class_validation.csv    # 三个模型的逐类 P/R/F1
│   ├── reference_summary.csv       # 三个模型的验证汇总
│   └── reference_config.json       # 参照配置与数据指纹
├── figures/                        # 样例、固定对照、选参、方法迁移、逐类 F1
└── tools/                          # 生成选参汇总表、图表和本地交接材料
```

- 只做了验证阶段：`refit`/`test` 由 D 在方案锁定后执行，本目录**没有**任何测试集数字，`test_results.csv` 也不在本目录。
- 固定对照与 6 组搜索来自同一次 `validate`（`results/task3`）；扩展 10 组来自独立目录（`results/task3_extended`）。两张表分开保存，搜索后的提升不归因于单一项改动。


- 耗时为本机实测，含特征处理与拟合、不含读文件/预测/作图；不同次运行有±20% 波动（例如扩展目录里 HOG `C=10` 一次为 23.9s），跨机器比较只看量级。
- 两组易混类别的选取、双向错分与错例原因见 `../error-analysis/`（组长）；自主策略见 `../strategy/`（D）。本目录不预设策略方向。
