"""L1 模型合同检查；只用合成输入，不读数据或更新权重。"""
from pathlib import Path
import sys
import unittest

import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from models.optimized_cnn import OptimizedCNN
from models.simple_cnn import SimpleCNN


class LightweightModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_rgb_batches_produce_finite_class_logits(self):
        for batch, classes, height, width in (
            (1, 3, 128, 128),
            (4, 3, 128, 128),
            (32, 3, 128, 128),
            (2, 5, 160, 96),
        ):
            with self.subTest(batch=batch, classes=classes, size=(height, width)):
                model = OptimizedCNN(num_classes=classes).eval()
                with torch.inference_mode():
                    logits = model(torch.randn(batch, 3, height, width))
                self.assertEqual(tuple(logits.shape), (batch, classes))
                self.assertTrue(torch.isfinite(logits).all().item())

    def test_backbone_preserves_baseline_features_with_same_weights(self):
        baseline = SimpleCNN().eval()
        lightweight = OptimizedCNN().eval()
        lightweight.features.load_state_dict(baseline.features.state_dict(), strict=True)
        images = torch.randn(2, 3, 128, 128)
        with torch.inference_mode():
            expected = baseline.features(images)
            actual = lightweight.features(images)
        self.assertEqual(tuple(actual.shape), (2, 64, 16, 16))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_forward_returns_raw_logits_for_cross_entropy(self):
        model = OptimizedCNN().eval()
        expected = torch.tensor([-2.0, 0.5, 4.0])
        with torch.no_grad():
            model.classifier[-1].weight.zero_()
            model.classifier[-1].bias.copy_(expected)
        with torch.inference_mode():
            logits = model(torch.randn(2, 3, 128, 128))
        torch.testing.assert_close(logits, expected.expand(2, -1))

    def test_cross_entropy_gradients_reach_backbone_without_weight_updates(self):
        model = OptimizedCNN()
        before = {name: value.detach().clone() for name, value in model.named_parameters()}
        logits = model(torch.randn(2, 3, 128, 128))
        loss = F.cross_entropy(logits, torch.tensor([0, 2]))
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        for name, parameter in model.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all().item())
                self.assertGreater(parameter.grad.abs().sum().item(), 0)
                torch.testing.assert_close(parameter.detach(), before[name], rtol=0, atol=0)

    def test_parameter_budget_matches_head_only_replacement(self):
        baseline = SimpleCNN()
        lightweight = OptimizedCNN()
        self.assertEqual(sum(p.numel() for p in baseline.parameters()), 2_121_251)
        self.assertEqual(sum(p.numel() for p in lightweight.features.parameters()), 23_584)
        self.assertEqual(sum(p.numel() for p in lightweight.classifier.parameters()), 195)
        self.assertEqual(sum(p.numel() for p in lightweight.parameters()), 23_779)


if __name__ == "__main__":
    unittest.main(verbosity=2)
