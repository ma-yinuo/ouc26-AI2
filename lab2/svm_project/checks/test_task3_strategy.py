"""Task 3 策略守卫检查（D）：验证未完成不写配置；旧结果目录测试时跳过专项分析。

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
        # 真实运行扫描；锁定名不可能成为验证最优，必然触发不一致。
        with patch.object(strategy, "LOCKED_NAME", "no_such_model"):
            with self.assertRaisesRegex(ValueError, "与锁定的 no_such_model 不同"):
                self.validate()
        self.assertTrue((self.cfg.output / "strategy_search_validation.csv").exists())
        self.assertFalse(self.config_path.exists())

    def test_config_written_only_after_sweep(self):
        seen = []
        def fake_sweep(cfg, data):
            seen.append(self.config_path.exists())
            return strategy.LOCKED_NAME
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
