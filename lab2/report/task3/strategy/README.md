# Task 3 服装自主策略（成员 D）

> 状态：验证对照、方案锁定、`refit → test` 均已完成。验证阶段的参照来自 C 的交接
> `lab2/handoff/task3_reference_C/`，两组易混类别来自组长的[验证错例分析](../error-analysis/README.md)，
> 数据指纹与二者一致。测试成绩只用于报告，未反向调参。

## 结论

| 阶段 | 模型 | Accuracy | Macro-F1 |
|---|---|---|---|
| 验证 | 最优 HOG（C 的 `selected`，HOG + linear C=0.1） | 0.8775 | 0.8768 |
| 验证 | **策略**（HOG + 像素 PCA 融合，像素分支平衡，linear C=0.1） | **0.8930** | **0.8925** |
| 测试 | 像素基线（`baseline`，pixels + linear C=1） | 0.8280 | 0.8263 |
| 测试 | 最优 HOG（`selected`） | 0.8820 | 0.8817 |
| 测试 | **最终模型（`strategy`）** | **0.8875** | **0.8877** |

- **验证集**：策略比最优 HOG 的 Macro-F1 高 1.57 pt，10 类 F1 都没有下降，两组易混类别的双向错分
  分别减少 8 次和 3 次，错分也没有转移到第三类（如 Coat）。按「验证 Macro-F1 选优」锁定该配置。
- **测试集**：最终模型比像素基线的 Macro-F1 高 6.14 pt（错分 344 → 225 张），比最优 HOG 高
  0.60 pt（236 → 225 张）。领先幅度比验证集小，符合「验证最优值偏高」的预期。
- **两组易混类别在测试集上没有改善**：相对最优 HOG，T-shirt/top↔Shirt 的双向错分为 42 → 44，
  Pullover↔Shirt 为 33 → 33。测试集上的增益主要来自 Coat、Dress、Pullover、Bag，而不是策略最初瞄准的
  衬衫类混淆。这一点见下文「分析与局限」。

## 复现命令

```powershell
cd lab2/svm_project
python main.py --task 3 --stage validate --output results/task3_final
python main.py --task 3 --stage refit    --output results/task3_final
python main.py --task 3 --stage test     --output results/task3_final
```

- `validate`：先删除目录中的旧 `selected_config.json`，运行 C 的固定对照与选参，再运行策略扫描
  （`tasks/task3_strategy.py`）。扫描完整结束、且验证赢家的参数字典与锁定配置逐项相同后，才把 `baseline`、
  `hog_reference`、`selected` 和 `strategy` 一起写入 `selected_config.json`；写入的 `strategy` 就是这份通过核对的
  赢家参数。扫描中断或参数不一致时直接报错，不写配置，因此 refit 无法读取未完成或未核对的验证结果。
- `refit`：在 8,000 训练 + 2,000 验证上重训 4 个模型（公共流程，不改动）。
- `test`：公共 `evaluate_test` 为每个模型输出分类报告、混淆矩阵和前 8 张错例，然后
  `analyze_test` 只读取测试预测，统计两组类别的双向错分、去向，并画出 8 张两组类别错例。
  结果目录没有 `strategy` 模型时（如 C 的旧目录），通用测试照常完成，只跳过专项分析并给出提示。

完整产物在本机的 `svm_project/results/task3_final/`（含模型和逐样本预测，不上传）。本目录只放精选证据，
按阶段分为 `validation/` 和 `test/`。

## 环境与数据

- Python 3.12.7（Anaconda）；scikit-learn 1.5.1；scikit-image 0.24.0；numpy 1.26.4；pandas 2.2.2；
  matplotlib 3.9.2；joblib 1.4.2。Windows 11（10.0.26300），Intel Core i9-14900HX（CPU）。
- 分支 `lab2/D-strategy`，基于 `main` 的 `faea009`（已含 #26、#27）。代码提交号：实验结果由 `2810b79` 产生；审阅修复见 `dac6fc4`、`1885eef`，修复后重跑结果除耗时外一致。
- Fashion-MNIST 官方 IDX 文件；每类抽 1,000 张作开发集（8,000 训练 / 2,000 验证），官方测试集每类抽 200 张
  （共 2,000 张），种子 42。数据指纹 `32810c6e45c28c8487d9717aac075f6674d0063ee68453fc2943f129d7a8e443`，
  与 C 的参照和组长的错例分析一致。

## 策略设计理由

1. **错例观察**：组长的[验证错例分析](../error-analysis/README.md)显示，参照模型（HOG + linear C=1）
   错分的 297 张中，T-shirt/top↔Shirt（55 次）和 Pullover↔Shirt（44 次）占三分之一，Shirt 召回率只有
   0.585。从[错例图](../error-analysis/validation_error_examples.png)看，被混淆的样本长袖、肩线、衣身轮廓
   都很接近，能区分它们的领口、门襟、下摆等细节很弱。
2. **假设**：4×4 cell 的 HOG 在 28×28 图上只有 7×7 个单元，再经过 2×2 block 归一化，细节会被平均掉；
   而且 HOG 只看梯度方向，丢掉了绝对亮度和整体灰度分布（例如衣身中部的明暗、深色和浅色衣物的差别）。
3. **改法**：保留 HOG 的梯度描述，再并联一路像素强度特征（标准化后用 PCA 保留 95% 方差，训练时 241 维），
   和 1296 维的 HOG 拼接；分类器仍是线性 SVM。
4. **尺度失衡**：如果直接拼接，像素分支每个样本的平均平方范数约 745，HOG 分支约 34。在线性核的点积里，
   像素分支约占 96%，HOG 的梯度信息几乎被淹没。
5. **平衡**：把像素分支整体乘一个系数 s，使两路在训练集上的平均平方范数相等。s 只由训练数据计算
   （验证阶段 s ≈ 0.215），不接触验证集或测试集。
6. **控制变量**：同一批验证样本；纯 HOG 和三种融合方式使用同一组 C = 0.01 / 0.1 / 1 / 10；选优规则与
   `search_parameters` 一致（验证 Macro-F1 最大，平分时取先列出的）。

实现见 [`tasks/task3_features.py`](../../../svm_project/tasks/task3_features.py)（`HogPixelFusion`，
兼容 sklearn，像素分支的 scaler、PCA 和平衡系数都在 `fit` 时只用训练数据学习）和
[`tasks/task3_strategy.py`](../../../svm_project/tasks/task3_strategy.py)。

## 验证阶段（validation）

### C 扫描（验证 Macro-F1）

全部 16 个候选见 [`strategy_search_validation.csv`](validation/strategy_search_validation.csv)。

| 特征 | C=0.01 | C=0.1 | C=1 | C=10 |
|---|---|---|---|---|
| `hog`（参照族） | 0.8641 | 0.8768 | 0.8507 | 0.8349 |
| `hog_pixels`（直接拼接） | 0.8756 | 0.8717 | 0.8546 | 0.8536 |
| `hog_pixels` + 整体标准化 | 0.8719 | 0.8616 | 0.8616 | 0.8616 |
| **`hog_pixels` + 像素分支平衡** | 0.8831 | **0.8925** | 0.8687 | 0.8649 |

直接拼接只在 C=0.01 时接近最优 HOG，整体标准化反而更差；只有平衡像素分支后，融合在每个 C 下都高于
对应的纯 HOG。说明收益来自两路特征的互补，前提是不让像素分支压住 HOG。

### 总体与逐类

见 [`strategy_comparison_validation.csv`](validation/strategy_comparison_validation.csv) 和
[`strategy_per_class_validation.csv`](validation/strategy_per_class_validation.csv)。

| 模型 | 特征维数 | Accuracy | Macro-F1 | 训练耗时 |
|---|---|---|---|---|
| 参照 `hog_C1` | 1296 | 0.8515 | 0.8507 | 6.0 s |
| 最优 HOG `hog_C0.1` | 1296 | 0.8775 | 0.8768 | 6.1 s |
| 策略 `hog_pixels_bal_C0.1` | 1537 | **0.8930** | **0.8925** | 7.3 s |

| 类别 | 参照 C=1 | 最优 HOG C=0.1 | 策略 | Δ（策略 − 最优 HOG） |
|---|---|---|---|---|
| Sneaker | 0.900 | 0.927 | 0.958 | +0.031 |
| Shirt | 0.606 | 0.660 | 0.688 | +0.028 |
| Coat | 0.749 | 0.796 | 0.817 | +0.021 |
| Sandal | 0.923 | 0.946 | 0.967 | +0.020 |
| Pullover | 0.790 | 0.832 | 0.850 | +0.018 |
| Ankle boot | 0.929 | 0.944 | 0.960 | +0.016 |
| T-shirt/top | 0.801 | 0.826 | 0.840 | +0.014 |
| Bag | 0.975 | 0.978 | 0.982 | +0.005 |
| Dress | 0.851 | 0.879 | 0.881 | +0.002 |
| Trouser | 0.982 | 0.980 | 0.982 | +0.002 |

**受益与退步**（策略 − 最优 HOG，见逐类 CSV 的 precision / recall）：受益最多的是 Sneaker（F1 +0.031）、
Shirt（+0.028）、Coat（+0.021）；10 类 F1 都没有下降。退步只有两处，各差 1 张：Dress 召回率
0.930 → 0.925（少对 1 张），目标方向 Shirt → Pullover 18 → 19 次（见下表）。

Δ 由未取整的 F1 计算，可能与表中三位小数直接相减相差 0.001。

验证混淆矩阵：[最优 HOG](validation/hog_C0.1/confusion_matrix.png) ·
[策略](validation/hog_pixels_bal_C0.1/confusion_matrix.png)（目录内另有分类报告和计数表）。

### 两组易混类别（验证）

两组类别按组长确认的编号固定为 (0, 6) 和 (2, 6)。见
[`strategy_pair_change_validation.csv`](validation/strategy_pair_change_validation.csv)。
括号内比例以该方向真实类别的验证样本数（每类 200 张）为分母。

| 类别对 | 方向 | 参照 C=1 | 最优 HOG C=0.1 | 策略 |
|---|---|---|---|---|
| T-shirt/top ↔ Shirt | T恤 → 衬衫 | 28 次（14.0%） | 23 次（11.5%） | 20 次（10.0%） |
| | 衬衫 → T恤 | 27 次（13.5%） | 27 次（13.5%） | 22 次（11.0%） |
| | **双向合计** | 55 次 | 50 次 | **42 次** |
| Pullover ↔ Shirt | 套头衫 → 衬衫 | 20 次（10.0%） | 19 次（9.5%） | 15 次（7.5%） |
| | 衬衫 → 套头衫 | 24 次（12.0%） | 18 次（9.0%） | 19 次（9.5%） |
| | **双向合计** | 44 次 | 37 次 | **34 次** |

**是否转移到第三类**（组长要求检查）：[`strategy_pair_destinations_validation.csv`](validation/strategy_pair_destinations_validation.csv)
列出了真实 T-shirt/top、Pullover、Shirt 被预测到的每一类。Shirt → Coat 为 21（参照）→ 20（最优 HOG）→ 18（策略），
Pullover → Coat 为 13 → 14 → 9，Shirt 的正确数为 117 → 126 → 132。两组错分减少的同时，流向 Coat 的
也减少了，不是把错误转移到第三类。

## 正式测试（test）

方案锁定后，4 个模型在合并的 10,000 张训练 + 验证样本上重训，再用保留的 2,000 张测试集评价一次。
重训后策略的像素 PCA 为 244 维，总维数 1540。见 [`test_results.csv`](test/test_results.csv)、
[`refit_summary.csv`](test/refit_summary.csv) 和锁定配置 [`selected_config.json`](test/selected_config.json)。

### 总体

| 模型 | 特征维数 | Accuracy | Macro-F1 | 错分张数 | 重训耗时 |
|---|---|---|---|---|---|
| 像素基线 `baseline` | 784 | 0.8280 | 0.8263 | 344 | 2.9 s |
| HOG 参照 `hog_reference`（C=1） | 1296 | 0.8595 | 0.8590 | 281 | 8.6 s |
| 最优 HOG `selected`（C=0.1） | 1296 | 0.8820 | 0.8817 | 236 | 8.9 s |
| **最终模型 `strategy`** | 1540 | **0.8875** | **0.8877** | **225** | 10.1 s |

### 分类报告与混淆矩阵

- 像素基线：[分类报告](test/baseline/classification_report.txt) · [混淆矩阵](test/baseline/confusion_matrix.png) · [计数](test/baseline/confusion_counts.csv)
- 最优 HOG：[分类报告](test/selected/classification_report.txt) · [混淆矩阵](test/selected/confusion_matrix.png) · [计数](test/selected/confusion_counts.csv)
- 最终模型：[分类报告](test/strategy/classification_report.txt) · [混淆矩阵](test/strategy/confusion_matrix.png) · [计数](test/strategy/confusion_counts.csv)

![最终模型的测试混淆矩阵（按真实类别归一化）](test/strategy/confusion_matrix.png)

逐类 F1（测试）：

| 类别 | 像素基线 | 最优 HOG | 最终模型 | Δ（最终 − 最优 HOG） |
|---|---|---|---|---|
| T-shirt/top | 0.770 | 0.844 | 0.831 | −0.013 |
| Trouser | 0.955 | 0.980 | 0.985 | +0.005 |
| Pullover | 0.725 | 0.818 | 0.834 | +0.016 |
| Dress | 0.813 | 0.872 | 0.888 | +0.016 |
| Coat | 0.744 | 0.813 | 0.830 | +0.017 |
| Sandal | 0.923 | 0.957 | 0.962 | +0.005 |
| Shirt | 0.555 | 0.685 | 0.688 | +0.003 |
| Sneaker | 0.914 | 0.930 | 0.933 | +0.003 |
| Bag | 0.929 | 0.960 | 0.972 | +0.013 |
| Ankle boot | 0.936 | 0.958 | 0.953 | −0.005 |

Δ 由未取整的 F1 计算，可能与表中三位小数直接相减相差 0.001。

相对像素基线，10 类 F1 全部提高，Shirt 提高最多（+0.133）。相对最优 HOG，8 类提高，T-shirt/top 和
Ankle boot 略降。Shirt 召回率为 0.505（基线）→ 0.670（最优 HOG）→ 0.695（最终），但精确率从 0.702 降到 0.681，
所以 F1 基本持平。

### 两组易混类别（测试）

见 [`test_pair_change.csv`](test/test_pair_change.csv) 和 [`test_pair_destinations.csv`](test/test_pair_destinations.csv)。
括号内比例以该方向真实类别的测试样本数（每类 200 张）为分母。

| 类别对 | 方向 | 像素基线 | HOG 参照 C=1 | 最优 HOG | 最终模型 |
|---|---|---|---|---|---|
| T-shirt/top ↔ Shirt | T恤 → 衬衫 | 22 次（11.0%） | 23 次（11.5%） | 21 次（10.5%） | 23 次（11.5%） |
| | 衬衫 → T恤 | 36 次（18.0%） | 28 次（14.0%） | 21 次（10.5%） | 21 次（10.5%） |
| | **双向合计** | 58 次 | 51 次 | 42 次 | **44 次** |
| Pullover ↔ Shirt | 套头衫 → 衬衫 | 16 次（8.0%） | 19 次（9.5%） | 19 次（9.5%） | 20 次（10.0%） |
| | 衬衫 → 套头衫 | 26 次（13.0%） | 16 次（8.0%） | 14 次（7.0%） | 13 次（6.5%） |
| | **双向合计** | 42 次 | 35 次 | 33 次 | **33 次** |

相对像素基线，两组分别减少 14 次和 9 次；相对最优 HOG，两组基本持平（+2、0）。Shirt → Coat 在测试集上为
22（基线）→ 16（最优 HOG）→ 17（最终），Pullover → Coat 为 20 → 14 → 8。

### 测试错例（8 + 8 张）

以下均为**测试集**错例，用来说明最终模型；与组长整理的验证错例分开。行号为测试集内序号，括号里是
Fashion-MNIST 官方测试文件的行号。

**两组易混类别**（每个方向按测试顺序取前 2 张，[`test_pair_errors.json`](test/test_pair_errors.json)）：

![最终模型在两组易混类别上的 8 张测试错例](test/test_pair_errors.png)

| 位置 | 测试行号 | 真实 → 预测 |
|---|---|---|
| 第 1 行 1–2 | 198（8348）、259（263） | T-shirt/top → Shirt |
| 第 1 行 3–4 | 173（2006）、304（2417） | Shirt → T-shirt/top |
| 第 2 行 1–2 | 88（9574）、117（3082） | Pullover → Shirt |
| 第 2 行 3–4 | 268（2469）、579（302） | Shirt → Pullover |

- **T-shirt/top ↔ Shirt**：前两张 T 恤一张是宽松下摆、一张胸前有大块印字，后两张衬衫都是短袖，一张竖条纹，
  一张格纹。四张的外轮廓都是「短袖 + 方形衣身」，能区分两类的领口和门襟在 28×28 下只有一两个像素。
  条纹、格纹和印字本身又会产生大量梯度和亮度变化，HOG 和像素两路都可能把这些花纹当成区分依据，
  而真正决定类别的是领型。
- **Pullover ↔ Shirt**：四张都是长袖、肩线平直，其中三张衣身亮度均匀。被判成衬衫的套头衫有一件是深色大印花，
  内部纹理杂乱；被判成套头衫的两件衬衫看不出门襟或纽扣，领口也很小。在这个分辨率下，二者唯一可靠的差别
  （前襟开合）基本不可见，两路特征都拿不到这条信息。

**最终模型前 8 张测试错例**（公共流程按测试顺序取前 8 张，[`errors.json`](test/strategy/errors.json)，共 225 张错分）：

![最终模型的前 8 张测试错例](test/strategy/errors.png)

这 8 张里有 3 张 Sneaker → Ankle boot：都是高帮运动鞋，鞋帮高度接近踝靴，侧面轮廓几乎一样。
另有 T-shirt/top → Dress（长款上衣）、Dress → T-shirt/top（短款直筒裙）、Pullover → T-shirt/top（宽横条纹）、
Trouser → Dress（细长且中间无缝隙的裤子）和 Shirt → Coat（深色、带纹理的长袖）。这些错例的共同点是：
真实类别的关键特征（鞋帮高度、衣长、裤腿间隙、领型）在灰度轮廓上和相邻类别重叠。像素和 HOG
都只描述外形与边缘，没有更高层的部件信息。

## 分析与局限

- **验证与测试的差距**：验证集上策略比最优 HOG 高 1.57 pt，测试集上只高 0.60 pt（11 张）。策略这边在验证集上比较了
  12 个融合配置、C 的选参比较了 6 个，候选越多，验证最优值越容易偏高。测试集 2,000 张，0.6 pt 只差 11 张，
  这部分优势不能算稳定的显著提升；但相对像素基线 +6.14 pt 的提升是明确的。
- **策略没有在测试集上解决目标问题**：验证集上两组双向错分减少 8 次和 3 次，测试集上相对最优 HOG 是 +2 和 0。
  Shirt 的召回率提高了，但精确率下降，说明像素分支让模型更愿意预测 Shirt，而不是更准确地分辨衬衫。
  按设计理由第 1、2 条，领口、门襟这类细节在 28×28 下只占极少像素，像素强度和 7×7 的 HOG 都描述不出来。
  要针对这两组类别，还需要更细的局部特征（例如 2×2 cell 的 HOG、只取上半身区域的特征）或非线性核，
  这些不在本次锁定方案内。
- **增益来源**：测试集上最终模型的提升主要在 Coat、Dress、Pullover、Bag。Pullover → Coat 从 14 降到 8，
  说明像素分支带来的整体亮度和衣长信息，有助于区分外形相近但亮度分布不同的类别。
- **代价**：维数 1296 → 1540，重训耗时 8.9 s → 10.1 s。
- 测试结果只用于报告，没有根据测试成绩修改任何配置。

## 公共代码改动

- `model.py`：`build_pipeline` 新增 `feature == "hog_pixels"` 分支，用 `pixel_balance` 控制平衡。
  `pixels`、`hog` 两条路径不变。规范约定 `model.py` 的公共改动由 B 统一提交；B 的 #26 没有改 `model.py`，
  所以由 D 直接提交这个分支，请组长审阅、B 知悉。
- `tasks/task3.py`（D 负责）：`validate` 先完成策略扫描并核对锁定配置，再写入含 `"strategy"` 的
  `selected_config.json`；`test` 结束后，目录含 `strategy` 时调用 `analyze_test`，否则跳过。
  C 的 `baseline`、`hog_reference`、`selected` 含义不变。
- `tasks/task3_strategy.py` 的验证扫描通过公共 `build_pipeline` 构造候选模型，与 refit 重建模型是同一段代码，
  所以通过核对的参数字典对应的就是验证时评价的那个模型。
- 公共 `train.py`、`test.py`、`visualize.py` 未改动；`checks/test_workflow.py` 通过。
- 新增 `checks/test_task3_strategy.py`（D）：回归检查上述守卫。共 7 项：扫描中断后不留配置；
  验证赢家与锁定配置不一致时报错且不写配置；赢家名称相同、只有参数（C）不同时也拒绝；写入的 `strategy`
  等于通过核对的赢家参数；验证扫描的锁定候选与 refit 重建的模型结构相同；配置只在扫描完成后写出；旧结果目录测试时跳过专项分析。
  使用随机小图，不依赖 Fashion-MNIST 原始文件。在 `svm_project` 下运行
  `python -m unittest discover -s checks` 即可。
- 锁定配置：`{"feature": "hog_pixels", "kernel": "linear", "C": 0.1, "pixel_balance": true}`。
  **不要**再加 `"standardize"`：整体标准化已作为对照验证过（最高 0.8719），效果更差。

## 待办

- [x] 使用组长确认的两组类别 (0, 6)、(2, 6)（`CONFIRMED_PAIRS`）。
- [x] 检查错分是否转移到第三类（验证集与测试集的去向表）。
- [x] 锁定策略配置，执行 `refit → test`。
- [x] 像素基线与最终模型的测试对照、分类报告、混淆矩阵，以及至少 8 张测试错例和原因分析。
- [ ] 组长确认锁定配置和本节结论。
- [x] 提交后回填代码提交号。
