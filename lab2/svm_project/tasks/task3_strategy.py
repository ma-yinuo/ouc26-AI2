"""D 的 Task 3 策略前后对照（validate 对照与 test 后整理）。

本模块归 D 维护。validate 阶段的扫描直接构造 Pipeline（不经过 model.build_pipeline），在同一
验证集上扫描「HOG」与三种「HOG + 像素 PCA 融合」变体在不同 C 下的表现：

- hog               参照族，与 C 的 hog_reference / selected 同一特征
- hog_pixels        直接拼接（像素分支未调尺度）
- hog_pixels_std    拼接后整体 StandardScaler
- hog_pixels_bal    像素分支按训练集范数缩放到与 HOG 相当

输出：
- strategy_search_validation.csv  全部候选的总体指标
- strategy_comparison.csv         参照(HOG C=1) / 最优 HOG / 最优策略 三行汇总
- strategy_per_class.csv          上述三个模型的逐类指标
- strategy_pair_change.csv        两组易混类别的双向错分变化
- strategy_pair_destinations.csv  两组类别的真实样本被预测到哪一类（检查是否转移到第三类）
- validation_<model>/              参照、最优 HOG、锁定策略的验证分类报告、混淆矩阵和错例

公共 model.py 已有 feature=="hog_pixels" 分支，与本模块 _build 构造的模型一致。
run_strategy_comparison 在扫描完成且验证最优等于 LOCKED_STRATEGY 时才返回，否则抛错；
tasks/task3.py 只在它成功返回后才以 "strategy" 写入 selected_config.json。
test 之后 analyze_test 只读取预测结果，不做任何拟合或选参；结果目录没有策略模型时由
tasks/task3.py 跳过。
"""
from itertools import product

from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC

import numpy as np
import pandas as pd

from config import FASHION_NAMES
from model import normalize, hog_features
from train import fit_model
from utils import metric_row, save_table, save_json
from visualize import write_evaluation, plot_samples
from tasks.task3_features import HogPixelFusion

# 组长在 report/task3/error-analysis/ 确认的两组易混类别（基于参照 hog_reference）：
# T-shirt/top(0)↔Shirt(6)、Pullover(2)↔Shirt(6)。设为 None 时退回自动选择。
CONFIRMED_PAIRS = [(0, 6), (2, 6)]

# 方案锁定的策略配置：验证 Macro-F1 最优的融合变体（hog_pixels_bal_C0.1）。
# 由 tasks/task3.py 写入 selected_config.json 的 "strategy"，refit/test 直接复用。
LOCKED_STRATEGY = {"feature": "hog_pixels", "kernel": "linear", "C": 0.1,
                   "pixel_balance": True}
LOCKED_NAME = "hog_pixels_bal_C0.1"

# C 的 selected 落在 C=0.1（原网格的下边界），所以向下多扫一档。
STRATEGY_C = [0.01, 0.1, 1, 10]

# 变体名 → (特征, 是否整体标准化, 是否平衡像素分支)
VARIANTS = {
    "hog": ("hog", False, False),
    "hog_pixels": ("hog_pixels", False, False),
    "hog_pixels_std": ("hog_pixels", True, False),
    "hog_pixels_bal": ("hog_pixels", False, True),
}

REFERENCE = "hog_C1"


def _build(cfg, variant, C):
    feature, standardize, balance = VARIANTS[variant]
    steps = [FunctionTransformer(normalize)]
    if feature == "hog":
        steps.append(FunctionTransformer(hog_features, kw_args=cfg.hog))
    else:
        steps.append(HogPixelFusion(**cfg.hog, balance=balance))
    if standardize:
        steps.append(StandardScaler())
    steps.append(SVC(kernel="linear", C=C))
    parameters = {"feature": feature, "kernel": "linear", "C": C}
    if standardize:
        parameters["standardize"] = True
    if balance:
        parameters["pixel_balance"] = True
    return make_pipeline(*steps), parameters


def _per_class(yva, predictions):
    rows = []
    for name, pred in predictions.items():
        rep = classification_report(yva, pred, labels=list(range(10)),
                                    target_names=FASHION_NAMES, output_dict=True,
                                    zero_division=0)
        for k, cls in enumerate(FASHION_NAMES):
            rows.append({"model": name, "class_id": k, "class": cls,
                         "precision": rep[cls]["precision"], "recall": rep[cls]["recall"],
                         "f1": rep[cls]["f1-score"], "support": int(rep[cls]["support"])})
    return rows


def _pairs(y, reference_pred):
    cm_ref = confusion_matrix(y, reference_pred, labels=list(range(10)))
    if CONFIRMED_PAIRS is None:
        pairs = sorted(((int(cm_ref[a, b] + cm_ref[b, a]), a, b)
                        for a in range(10) for b in range(a + 1, 10)), reverse=True)[:2]
        pairs = [(a, b) for _, a, b in pairs]
    else:
        pairs = [tuple(p) for p in CONFIRMED_PAIRS]
    return pairs


def _pair_change(yva, predictions, reference=REFERENCE):
    pairs = _pairs(yva, predictions[reference])
    rows = []
    for a, b in pairs:
        row = {"class_a_id": a, "class_a": FASHION_NAMES[a],
               "class_b_id": b, "class_b": FASHION_NAMES[b]}
        na, nb = int(sum(yva == a)), int(sum(yva == b))
        for name, pred in predictions.items():
            cm = confusion_matrix(yva, pred, labels=list(range(10)))
            row[f"{name}_a_to_b"] = int(cm[a, b])
            row[f"{name}_b_to_a"] = int(cm[b, a])
            row[f"{name}_a_to_b_rate"] = float(cm[a, b] / na) if na else 0.0
            row[f"{name}_b_to_a_rate"] = float(cm[b, a] / nb) if nb else 0.0
            row[f"{name}_both_count"] = int(cm[a, b] + cm[b, a])
        rows.append(row)
    return rows


def _pair_destinations(y, predictions, reference=REFERENCE):
    """两组类别涉及的真实类别（0/2/6）各被预测成哪一类，用于检查错分是否只是转移到第三类。"""
    classes = sorted({c for pair in _pairs(y, predictions[reference]) for c in pair})
    rows = []
    for name, pred in predictions.items():
        cm = confusion_matrix(y, pred, labels=list(range(10)))
        for k in classes:
            row = {"model": name, "true_id": k, "true_class": FASHION_NAMES[k],
                   "support": int(cm[k].sum()), "correct": int(cm[k, k])}
            row.update({FASHION_NAMES[j]: int(cm[k, j]) for j in range(10)})
            rows.append(row)
    return rows


def _pair_error_ids(y, pred, pairs, per_direction=2):
    """每组每个方向按样本顺序取前 per_direction 张错例。"""
    ids = []
    for a, b in pairs:
        for t, p in ((a, b), (b, a)):
            ids += np.flatnonzero((y == t) & (pred == p))[:per_direction].tolist()
    return ids


def run_strategy_comparison(cfg, data):
    Xtr, ytr = data.train
    Xva, yva = data.validation

    rows, predictions = [], {}
    grid = list(product(VARIANTS, STRATEGY_C))
    for i, (variant, C) in enumerate(grid):
        name = f"{variant}_C{C:g}"
        model, parameters = _build(cfg, variant, C)
        seconds = fit_model(model, Xtr, ytr)
        pred = model.predict(Xva)
        rows.append(metric_row(yva, pred, name, seconds, parameters,
                               model.steps[-1][1].n_features_in_))
        predictions[name] = pred
        print(f"Strategy {i+1}/{len(grid)} {name}: accuracy={rows[-1]['accuracy']:.4f} "
              f"macro_f1={rows[-1]['macro_f1']:.4f} dims={rows[-1]['dimensions']} "
              f"fit={seconds:.1f}s", flush=True)
    save_table(cfg.output / "strategy_search_validation.csv", rows)

    # 与 search_parameters 同一规则：验证 Macro-F1 最大，平分取先列出的候选。
    def best(prefix_ok):
        pool = [r for r in rows if prefix_ok(r["model"])]
        return max(pool, key=lambda r: r[cfg.selection_metric])["model"]

    best_hog = best(lambda m: m.startswith("hog_C"))
    best_strategy = best(lambda m: m.startswith("hog_pixels"))
    chosen = {REFERENCE: predictions[REFERENCE],
              best_hog: predictions[best_hog],
              best_strategy: predictions[best_strategy]}
    summary = [next(r for r in rows if r["model"] == m) for m in chosen]
    save_table(cfg.output / "strategy_comparison.csv", summary)
    save_table(cfg.output / "strategy_per_class.csv", _per_class(yva, chosen))
    save_table(cfg.output / "strategy_pair_change.csv", _pair_change(yva, chosen))
    save_table(cfg.output / "strategy_pair_destinations.csv", _pair_destinations(yva, chosen))
    for name, pred in chosen.items():
        write_evaluation(cfg.output, f"validation_{name}", pred, Xva, yva,
                         FASHION_NAMES, cfg.error_count)

    print(f"Best HOG: {best_hog}; best strategy: {best_strategy}", flush=True)
    print("Strategy comparison written to", cfg.output, flush=True)
    # 锁定配置必须等于本次验证最优；不一致时停止，调用方不会写出 selected_config.json。
    if best_strategy != LOCKED_NAME:
        raise ValueError(f"本次验证最优策略为 {best_strategy}，与锁定的 {LOCKED_NAME} 不同。"
                         "请复核验证结果并经组长确认后更新 LOCKED_STRATEGY，再重新运行 validate。")
    return best_strategy


def analyze_test(cfg, data, baseline="baseline", final="strategy", reference="hog_reference"):
    """正式测试后的专项整理：只读取 test 阶段写出的预测，不拟合、不选参。

    输出（均在 cfg.output/strategy_test_analysis/）：
    - test_pair_change.csv / test_pair_destinations.csv  像素基线、HOG 参照、最优 HOG、
      最终策略在测试集上的两组双向错分与去向
    - test_pair_errors.png / test_pair_errors.json       最终策略在两组类别上的 8 张测试错例
    """
    X, y = data.test
    names = [baseline, reference, "selected", final]
    predictions = {}
    for name in names:
        table = pd.read_csv(cfg.output / f"{name}_test" / "predictions.csv")
        if not np.array_equal(table["true"].to_numpy(), y):
            raise ValueError(f"{name} 的测试预测与当前测试集不一致")
        predictions[name] = table["predicted"].to_numpy()
    out = cfg.output / "strategy_test_analysis"
    out.mkdir(parents=True, exist_ok=True)
    save_table(out / "test_pair_change.csv", _pair_change(y, predictions, reference))
    save_table(out / "test_pair_destinations.csv", _pair_destinations(y, predictions, reference))
    # 与 _pair_change 同一来源：CONFIRMED_PAIRS 为 None 时按参照预测自动选两组。
    pairs = [(int(a), int(b)) for a, b in _pairs(y, predictions[reference])]
    ids = _pair_error_ids(y, predictions[final], pairs)
    plot_samples(out / "test_pair_errors.png", X, y, ids, FASHION_NAMES, predictions[final])
    save_json(out / "test_pair_errors.json", {
        "model": final, "pairs": pairs, "rule": "each direction: first 2 errors in test order",
        "items": [{"test_index": int(i), "true": FASHION_NAMES[int(y[i])],
                   "predicted": FASHION_NAMES[int(predictions[final][i])]} for i in ids]})
    print("Strategy test analysis written to", out, flush=True)
