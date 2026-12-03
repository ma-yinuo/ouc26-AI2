"""Task 2：定义数字对照关系，调用公共训练与测试模块。"""
from itertools import product
import json
from time import perf_counter
import numpy as np
from scipy.ndimage import rotate
from data import load_dataset
from model import build_pipeline
from train import (run_comparisons, search_parameters, freeze_selection,
                   refit_final_models, fit_model)
from test import evaluate_test
from utils import save_table, metric_row


def _target_confusions(y_true, y_pred):
    """计数 A 报告中关注的错分方向，统一按真实类→预测类记录。"""
    pairs = [(5, 7), (5, 9), (8, 4), (6, 4), (9, 1)]
    return {f"{actual}->{predicted}": int(np.sum((y_true == actual) & (y_pred == predicted)))
            for actual, predicted in pairs}


def run_rotation_strategy(settings, train_set, val_set):
    """使用 ±10°旋转扩充训练集，针对验证错例中观察到的倾斜字形。

    只对训练数据做增广；验证集保持原样。计时包含旋转处理和模型拟合。
    """
    X_train, y_train = train_set
    X_val, y_val = val_set
    parameters = {"kernel": "linear", "C": 1}
    baseline = build_pipeline(parameters, settings)
    baseline_seconds = fit_model(baseline, X_train, y_train)
    baseline_pred = baseline.predict(X_val)

    start = perf_counter()
    images = X_train.reshape(-1, 8, 8)
    rotated = [rotate(images, angle, axes=(1, 2), reshape=False, order=1,
                      mode="constant", cval=0, prefilter=False)
               for angle in (-10, 10)]
    X_augmented = np.concatenate([X_train, *(x.reshape(-1, 64) for x in rotated)])
    y_augmented = np.tile(y_train, 3)
    augmented_model = build_pipeline(parameters, settings)
    augmented_model.fit(X_augmented, y_augmented)
    augmented_seconds = perf_counter() - start
    augmented_pred = augmented_model.predict(X_val)

    rows = []
    for name, prediction, seconds, n_train, strategy in [
        ("D0_baseline", baseline_pred, baseline_seconds, len(y_train), "无增广"),
        ("rotation_pm10", augmented_pred, augmented_seconds, len(y_augmented),
         "训练图像±10°旋转；原样本与两组旋转样本合并")]:
        row = metric_row(y_val, prediction, name, seconds, parameters,
                         augmented_model.steps[-1][1].n_features_in_
                         if name == "rotation_pm10" else baseline.steps[-1][1].n_features_in_)
        row.update({"strategy": strategy, "n_train": n_train,
                    "target_confusions": json.dumps(_target_confusions(y_val, prediction),
                                                    ensure_ascii=False, sort_keys=True)})
        rows.append(row)
    return rows


def validate(cfg, data):
    X, _ = data.train
    # 固定条件对照使用同一个数值 gamma，避免标准化/PCA 时自动改变核参数。
    g = float(1 / (X.shape[1] * X.var()))
    baseline = {"kernel": "linear", "C": 1}
    rbf = {"kernel": "rbf", "C": 1, "gamma": g}
    experiments = {"D0": baseline, "D1": rbf,
                   "D2": {**rbf, "standardize": True},
                   "D3": {**rbf, "standardize": True, "pca": .95}}
    settings = {"dataset": cfg.dataset, "hog": cfg.hog}
    rows = run_comparisons(experiments, settings, data.train, data.validation)
    save_table(cfg.output / "ablation_validation.csv", rows)

    # 搜索与单变量对照分开：不能把搜索后的总提升归因于其中某个因素。
    candidates = [baseline]
    candidates += [{"kernel": "linear", "C": c} for c in cfg.c_values if c != 1]
    candidates += [{"kernel": "rbf", "C": c, "gamma": gamma,
                    "standardize": True, "pca": pca}
                   for c, gamma, pca in product(cfg.c_values, cfg.gamma_values, cfg.pca_values)]
    rows, winner = search_parameters(candidates, settings, data.train, data.validation,
                                     cfg.selection_metric)
    save_table(cfg.output / "search_validation.csv", rows)
    freeze_selection(cfg, data, candidates, rows, winner, {"baseline": baseline})

    # 独立验证 A 的错例分析启发的旋转增广；与参数搜索结果分开报告。
    strategy_rows = run_rotation_strategy(settings, data.train, data.validation)
    save_table(cfg.output / "strategy_validation.csv", strategy_rows)


def run(cfg, stage):
    data = load_dataset(cfg)
    if stage == "validate":
        validate(cfg, data)
    elif stage == "refit":
        refit_final_models(cfg, data)
    else:
        evaluate_test(cfg, data)
