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

两点值得写进报告：其一，两种特征的最优 `C` 都偏小（0.1），说明 28×28 服装图像在像素/HOG 空间里近似线性可分但边界不锐利，放大 `C` 只会让间隔变窄、验证分数下降（像素 0.8109、HOG 0.8349）；其二，`C=0.1` 的 HOG 相对 `C=1` 再涨 2.61 个百分点 Macro-F1，但两次运行耗时几乎相同（8.65s vs 8.91s），这部分收益几乎是免费的。

因此 **`selected` = HOG + linear + C=0.1**（验证 0.8775 / 0.8768），**`hog_reference` = HOG + linear + C=1**（固定对照中的 HOG 方案，不依赖搜索）。参照方案之所以取后者而不是 `selected`，是为了让组长做错例分析、D 做策略前后对照时有一个「不随搜索浮动」的共同基准；`selected` 作为更强的一档同时在交接材料中给出，D 若把策略建在它之上，也可直接对比。

## 5　Task 2 方法迁移到服装的验证

Task 2 在数字上验证过的三项手段是：RBF 核、标准化、PCA 降维。为确认它们是否适用于服装，另起一个独立结果目录运行扩展候选（`--extended`，不与基础选参混在一张表里归因）：

```powershell
python main.py --task 3 --stage validate --extended --output results/task3_extended
```

扩展组固定「像素 → StandardScale*r → PCA(95%) → RBF」，只变 `C ∈ {1,10}`、`gamma ∈ {scale, 0.01}` 共 4 组，加上原有 6 组*共 10 组（[`results/extended_validation.csv`](results/extended_validation.csv)）。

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
3. **`gamma` 是这套流程的敏感点。** 标准化后各维方差为 1，`gamma="scale"` 约为 1/(241×1)≈0.004，与数据尺度匹配；改用 `gamma=0.01` 后模型过平滑，Macro-F1 掉到 0.78 左右，且耗时没有下降。Task 2 的结论「gamma 需与标准化后的尺度一起看」在服装上同样成立。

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

交接材料位于 `lab2/handoff/task3_reference_C/`（相对本目录 `../../handoff/task3_reference_C/`），供组长与 D 直接取用。提交规范默认逐样本预测与图片留在本机，是否随本次交付一并入库由组长决定；下面列出的文件、列含义与定位规则在两种做法下都适用。

| 文件                                                    | 内容                                                                                                            |
| ----------------------------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| `reference_config.json`                               | 参照模型 `hog_reference` 与 `selected` 的完整配置、数据指纹与四个数据文件 SHA-256、划分规则、HOG 设置、软件版本、git 提交号                          |
| `predictions_hog_reference.csv`                       | 2,000 条验证样本：`val_index`、`global_train_index`、`image_offset`/`label_offset`、真实与预测类别编号/名称、是否正确、SVC 判决分数与 margin |
| `predictions_selected.csv`、`predictions_baseline.csv` | 同上，分别对应 `C=0.1` 与像素基线，供 D 做策略前后对照                                                                             |
| `errors_hog_reference.csv` 等                          | 仅错分样本；参照模型 297 条、`selected` 245 条、像素基线 355 条                                                                  |
| `images_hog_reference/`                               | 参照模型 297 张错例 PNG，文件名含 `val` 行号、官方行号、真实与预测类别                                                                   |
| `summary.csv`                                         | 三个模型在验证集上的 Accuracy、Macro-F1、错误数、维数                                                                           |

**样本定位规则。** `global_train_index` 就是官方 `train-images-idx3-ubyte.gz` 解码后数组（形状 60000×28×28）的行号，`X = read_idx(...)` 后直接 `X[global_train_index]` 即可取回原图；`image_offset = 16 + 784 × index`、`label_offset = 8 + index` 是解码缓冲区的字节偏移，便于不加载整份数据时定位。行号由固定种子重放抽样过程重建，并与 `svm_project/results/task3/indices.npz` 的 `val` 逐元素比对通过（`tools/export_handoff.py:rebuild_split`）。

**给组长的建议用法。** 直接对 `errors_hog_reference.csv` 按 `class_a → class_b` 统计，取双向总数最大的两组；`images_hog_reference/` 里已按真实/预测类别命名，选图不需要再解码 IDX。若要展示「参照 vs 最优线性」的差别，可对照 `predictions_selected.csv` 的 `correct` 列。

**给 D 的接口。** 参照模型固定为 `hog_reference`（HOG + linear + `C=1`，1,296 维），策略实验在同一验证集、同一 2,000 条样本上比较；`svm_project/results/task3/selected_config.json` 里的 `baseline`/`hog_reference`/`selected` 三份配置可直接被 `refit` 读取。C 未改动 `main.py` 与 `tasks/task3.py`，两个新增脚本只在本目录下读取结果与数据，不参与主流程；若 D 需要把验证预测写进入口，属于 `tasks/task3.py` 的改动，按分工由 D 处理。

## 8　复现

环境与数据准备（在 `lab2/svm_project` 下执行，Python 3.13.14）：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py --task 3 --stage validate --download
```

数据也可改用本地目录（三个阶段须一致）：`--data-dir "../fashion-mnist-master/fashion-mnist-master/data/fashion"`。基础对照与选参：

```powershell
python main.py --task 3 --stage validate
```

Task 2 方法迁移（独立目录，避免与基础选参混在一起归因）：

```powershell
python main.py --task 3 --stage validate --extended --output results/task3_extended
```

本目录表格、交接文件与图的再生成（在 `lab2` 下执行）：

```
./svm_project/.venv/Scripts/python.exe report/task3/baseline/tools/make_selection_table.py
./svm_project/.venv/Scripts/python.exe report/task3/baseline/tools/make_figures.py
./svm_project/.venv/Scripts/python.exe report/task3/baseline/tools/export_handoff.py
```

`export_handoff.py` 会重新拟合三个模型并校验验证分数与 `selected_config.json` 记录完全一致后才写出交接文件；不一致会直接报错停止，不会产出不可信的定位信息。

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
└── tools/                          # 三个只读脚本：选参汇总表、图表、交接材料
```

- 只做了验证阶段：`refit`/`test` 由 D 在方案锁定后执行，本目录**没有**任何测试集数字，`test_results.csv` 也不在本目录。
- 固定对照与 6 组搜索来自同一次 `validate`（`results/task3`）；扩展 10 组来自独立目录（`results/task3_extended`）。两张表分开保存，搜索后的提升不归因于单一项改动。


- 耗时为本机实测，含特征处理与拟合、不含读文件/预测/作图；不同次运行有±20% 波动（例如扩展目录里 HOG `C=10` 一次为 23.9s），跨机器比较只看量级。
- 两组易混类别的选取、双向错分与错例原因见 `../error-analysis/`（组长）；自主策略见 `../strategy/`（D）。本目录不预设策略方向。
