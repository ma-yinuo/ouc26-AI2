"""L1 独立入口的配置、检查点与结果归属检查，不训练。"""
from dataclasses import asdict
from pathlib import Path
import tempfile
import unittest

import torch

from models.optimized_cnn import OptimizedCNN
from tasks.lightweight.run import frozen_config, load_l1_checkpoint, make_summary


class LightweightRunnerTests(unittest.TestCase):
    def test_config_preserves_baseline_conditions_except_model(self):
        cfg = frozen_config()
        self.assertEqual(cfg.model_name, "optimized")
        self.assertEqual((cfg.seed, cfg.epochs, cfg.batch_size), (42, 10, 32))
        self.assertEqual((cfg.learning_rate, cfg.optimizer_name), (0.001, "Adam"))
        self.assertFalse(cfg.augmentation)
        self.assertEqual(cfg.weight_decay, 0)
        self.assertIsNone(cfg.scheduler_name)
        self.assertIsNone(cfg.sampler_strategy)

    def test_saved_l1_reloads_raw_logits_without_baseline_factory(self):
        model = OptimizedCNN()
        with torch.no_grad():
            model.classifier[-1].weight.zero_()
            model.classifier[-1].bias.copy_(torch.tensor([-2., .5, 4.]))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "best.pt"
            torch.save({"experiment_id": "L1", "config": asdict(frozen_config()),
                        "model_state_dict": model.state_dict()}, path)
            loaded, state = load_l1_checkpoint(path, torch.device("cpu"))
            with torch.inference_mode():
                logits = loaded(torch.zeros(2, 3, 128, 128))
            torch.testing.assert_close(logits, torch.tensor([[-2., .5, 4.], [-2., .5, 4.]]))
            self.assertFalse(loaded.training)
            self.assertEqual(state["experiment_id"], "L1")

    def test_summary_belongs_to_l1_not_e0(self):
        names = ["angular_leaf_spot", "bean_rust", "healthy"]
        run = {"selected_epoch": 2, "val_accuracy": .5, "parameters": 23779,
               "training_seconds": 1., "hardware": "test", "git_commit": "test"}
        metrics = {"accuracy": .5, "precision": .5, "recall": .5, "macro_f1": .5,
                   "class_names": names, "per_class": {c: {"recall": .5} for c in names}}
        row = make_summary(frozen_config(), run, metrics)
        self.assertEqual(row["experiment_id"], "L1")
        self.assertEqual(row["owner"], "组长")
        self.assertEqual(row["model"], "OptimizedCNN")
        self.assertEqual(row["artifact_path"], "lab3/experiments/L1/seed-42/")


if __name__ == "__main__":
    unittest.main(verbosity=2)
