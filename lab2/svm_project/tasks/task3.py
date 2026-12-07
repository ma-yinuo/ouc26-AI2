"""Task 3：像素与 HOG 对照、候选选参和服装错误分析。"""
from itertools import product
from config import FASHION_EXTENDED_C, FASHION_EXTENDED_GAMMA
from data import load_dataset
from train import search_parameters, freeze_selection, refit_final_models
from test import evaluate_test
from utils import save_table, read_json
from visualize import data_summary
from tasks.task3_strategy import run_strategy_comparison, analyze_test, LOCKED_STRATEGY


def validate(cfg, data):
    # 先删除旧配置：本次验证中途失败时，目录里不留下可被 refit 读取的配置。
    (cfg.output / "selected_config.json").unlink(missing_ok=True)
    baseline = {"feature": "pixels", "kernel": "linear", "C": 1}
    hog_baseline = {**baseline, "feature": "hog"}
    # 前两行固定 C=1，体现只改变特征的公平对照。
    candidates = [baseline, hog_baseline]
    candidates += [{"feature": f, "kernel": "linear", "C": c}
                   for f, c in product(["pixels", "hog"], [c for c in cfg.c_values if c != 1])]
    if cfg.extended:
        candidates += [{"feature": "pixels", "kernel": "rbf", "C": c,
                        "gamma": gamma, "standardize": True, "pca": .95}
                       for c, gamma in product(FASHION_EXTENDED_C, FASHION_EXTENDED_GAMMA)]
    rows, winner = search_parameters(candidates, {"dataset": cfg.dataset, "hog": cfg.hog},
                                     data.train, data.validation, cfg.selection_metric)
    save_table(cfg.output / "feature_comparison.csv", rows[:2])
    save_table(cfg.output / "search_validation.csv", rows)
    # D 的策略扫描必须完整跑完，且验证最优与锁定配置一致（否则抛错），之后才写配置。
    run_strategy_comparison(cfg, data)
    # "selected" 仍是 C 的选参结果；"strategy" 是 D 锁定的自主策略，二者一起 refit/test。
    freeze_selection(cfg, data, candidates, rows, winner,
                     {"baseline": baseline, "hog_reference": hog_baseline,
                      "strategy": LOCKED_STRATEGY})


def run(cfg, stage):
    data = load_dataset(cfg)
    if stage == "validate":
        data_summary(cfg.output, [data.train, data.validation, data.test], data.names)
        validate(cfg, data)
    elif stage == "refit":
        refit_final_models(cfg, data)
    else:
        evaluate_test(cfg, data)
        # 旧结果目录（如 C 的基础实验）没有策略模型：通用测试照常完成，只跳过 D 的专项分析。
        models = read_json(cfg.output / "selected_config.json")["models"]
        if "strategy" in models:
            analyze_test(cfg, data)
        else:
            print("该结果目录没有 strategy 模型，跳过 D 的专项分析。如需策略结果，"
                  "请在新目录依次运行 validate → refit → test。", flush=True)
