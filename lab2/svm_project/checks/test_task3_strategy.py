"""Task 3 策略守卫检查（D）：验证未完成或赢家参数与锁定配置不同时不写配置；
旧结果目录测试时跳过专项分析。

使用随机生成的 28×28 小图，不读取 Fashion-MNIST 原始文件，任何机器几秒内可运行。
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import contextlib
import io
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from config import get_task_config, FASHION_NAMES
from data import DatasetBundle
from model import build_pipeline
from train import freeze_selection
from utils import fingerprint, read_json, save_json
import tasks.task3 as task3
import tasks.task3_strategy as strategy


def synthetic_split(n_per_class, rng):
    y = np.repeat(np.arange(10), n_per_class)
    X = rng.integers(0, 256, (len(y), 28, 28)).astype(np.uint8)
    return X, y


class Task3StrategyGuards(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cfg = get_task_config(3, output=Path(self.tmp.name))
        rng = np.random.default_rng(0)
        train, val, test = (synthetic_split(n, rng) for n in (6, 2, 2))
        self.data = DatasetBundle(train, val, test, fingerprint(*train, *val, *test),
                                  list(FASHION_NAMES))
        self.config_path = self.cfg.output / "selected_config.json"

    def tearDown(self):
        self.tmp.cleanup()

    def validate(self):
        with contextlib.redirect_stdout(io.StringIO()):
            task3.validate(self.cfg, self.data)

    def test_interrupted_sweep_leaves_no_config(self):
        save_json(self.config_path, {"stale": True})  # 上一次运行留下的旧配置
        with patch.object(task3, "run_strategy_comparison", side_effect=RuntimeError("中断")):
            with self.assertRaises(RuntimeError):
                self.validate()
        self.assertFalse(self.config_path.exists())

    def test_locked_mismatch_stops_without_config(self):
        # 真实运行扫描；锁定配置的 C 不在网格中，不可能等于验证赢家。
        locked = {**strategy.LOCKED_STRATEGY, "C": 999}
        with patch.object(strategy, "LOCKED_STRATEGY", locked):
            with self.assertRaisesRegex(ValueError, "与锁定配置"):
                self.validate()
        self.assertTrue((self.cfg.output / "strategy_search_validation.csv").exists())
        self.assertFalse(self.config_path.exists())

    # 完整网格照常训练，只把 hog_pixels_bal_C0.1 的验证分数抬到最高，使它确定成为赢家。
    # 这正是锁定配置对应的候选，所以旧的「只比名称」检查会放行。
    WINNER_NAME = "hog_pixels_bal_C0.1"

    def validate_with_fixed_winner(self, locked):
        real_metric_row = strategy.metric_row
        def rigged(y_true, y_pred, name, *args):
            row = real_metric_row(y_true, y_pred, name, *args)
            if name == self.WINNER_NAME:
                row["macro_f1"] = 1.0
            return row
        with patch.object(strategy, "metric_row", side_effect=rigged), \
             patch.object(strategy, "LOCKED_STRATEGY", locked):
            self.validate()

    def test_same_name_different_params_rejected(self):
        # 赢家名称与锁定候选相同，只把锁定配置的 C 从 0.1 改成 10：必须拒绝且不写配置。
        locked = {**strategy.LOCKED_STRATEGY, "C": 10}
        with self.assertRaisesRegex(ValueError, "与锁定配置"):
            self.validate_with_fixed_winner(locked)
        self.assertFalse(self.config_path.exists())

    def test_written_strategy_is_verified_winner(self):
        self.validate_with_fixed_winner(dict(strategy.LOCKED_STRATEGY))
        self.assertEqual(read_json(self.config_path)["models"]["strategy"],
                         {"feature": "hog_pixels", "kernel": "linear", "C": 0.1,
                          "pixel_balance": True})

    def test_sweep_model_matches_refit_model(self):
        # 验证扫描评价的锁定候选，与 refit 按配置重建的模型结构和参数完全相同。
        swept, params = strategy._build(self.cfg, "hog_pixels_bal", 0.1)
        refit = build_pipeline(params, {"dataset": self.cfg.dataset, "hog": self.cfg.hog})
        self.assertEqual(params, strategy.LOCKED_STRATEGY)
        self.assertEqual(repr(swept), repr(refit))
        self.assertEqual(swept.get_params(deep=True).keys(), refit.get_params(deep=True).keys())

    def test_config_written_only_after_sweep(self):
        seen = []
        def fake_sweep(cfg, data):
            seen.append(self.config_path.exists())
            return dict(strategy.LOCKED_STRATEGY)
        with patch.object(task3, "run_strategy_comparison", side_effect=fake_sweep):
            self.validate()
        self.assertEqual(seen, [False])
        self.assertEqual(read_json(self.config_path)["models"]["strategy"],
                         strategy.LOCKED_STRATEGY)

    def test_old_directory_skips_strategy_analysis(self):
        # C 的旧配置：只有 baseline / hog_reference / selected，没有 strategy。
        models = {"baseline": {"feature": "pixels", "kernel": "linear", "C": 1},
                  "hog_reference": {"feature": "hog", "kernel": "linear", "C": 1}}
        freeze_selection(self.cfg, self.data, [{"feature": "hog", "kernel": "linear", "C": 0.1}],
                         [{"macro_f1": .5}], 0, models)
        out = io.StringIO()
        with patch.object(task3, "load_dataset", return_value=self.data), \
             patch.object(task3, "analyze_test", side_effect=AssertionError("不应运行专项分析")), \
             contextlib.redirect_stdout(out):
            task3.run(self.cfg, "refit")
            task3.run(self.cfg, "test")
        self.assertTrue((self.cfg.output / "test_results.csv").exists())
        self.assertIn("跳过 D 的专项分析", out.getvalue())


if __name__ == "__main__":
    unittest.main()
