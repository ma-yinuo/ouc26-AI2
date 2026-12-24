"""导出 L1 静态参数与合成输入形状；不读取图片、不训练。"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from models.optimized_cnn import OptimizedCNN
from models.simple_cnn import SimpleCNN


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="保存 JSON 和逐层 CSV；省略时只打印 JSON")
    args = parser.parse_args()
    torch.manual_seed(42)
    images = torch.zeros(1, 3, 128, 128)
    summaries = {}
    rows = []
    for name, model in (("SimpleCNN", SimpleCNN()), ("OptimizedCNN", OptimizedCNN())):
        model.eval()
        output = images
        with torch.inference_mode():
            for group_name in ("features", "classifier"):
                group = getattr(model, group_name)
                for index, layer in group.named_children():
                    output = layer(output)
                    rows.append({
                        "model": name,
                        "layer": f"{group_name}.{index}",
                        "type": type(layer).__name__,
                        "output_shape": list(output.shape),
                        "parameters": sum(p.numel() for p in layer.parameters()),
                    })
            logits = model(images)
        torch.testing.assert_close(output, logits)
        summaries[name] = {
            "parameters": sum(p.numel() for p in model.parameters()),
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "backbone_parameters": sum(p.numel() for p in model.features.parameters()),
            "classifier_parameters": sum(p.numel() for p in model.classifier.parameters()),
            "input_shape": list(images.shape),
            "output_shape": list(logits.shape),
        }
    baseline = summaries["SimpleCNN"]["parameters"]
    lightweight = summaries["OptimizedCNN"]["parameters"]
    report = {
        "stage": "preflight",
        "formal_training_performed": False,
        "data_used": "synthetic tensors only; no dataset access",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {"python": platform.python_version(), "torch": torch.__version__, "device": "cpu"},
        "reference_sha256": {
            name: hashlib.sha256((PROJECT_ROOT / "models" / name).read_bytes()).hexdigest()
            for name in ("simple_cnn.py", "optimized_cnn.py")
        },
        "models": summaries,
        "parameter_reduction_percent": 100 * (1 - lightweight / baseline),
        "baseline_classifier_share_percent": 100 * summaries["SimpleCNN"]["classifier_parameters"] / baseline,
        "baseline_to_lightweight_parameter_ratio": baseline / lightweight,
    }
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "parameter-summary.json").write_text(text, encoding="utf-8")
        with (args.output_dir / "layer-shapes.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["model", "layer", "type", "output_shape", "parameters"])
            writer.writeheader()
            writer.writerows(rows)
    print(text, end="")


if __name__ == "__main__":
    main()
