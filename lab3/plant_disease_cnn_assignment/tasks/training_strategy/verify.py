"""D：复核 T1/S1 检查点与指标。"""
import argparse
import json
from pathlib import Path

import torch
from torch import nn

from records import sha256
from tasks.training_strategy.run import (
    build_dataloaders_d,
    compute_metrics,
    evaluate,
)
from config import Config
from models import build_model


def load_checkpoint(path, device):
    state = torch.load(path, map_location=device, weights_only=True)
    config = Config(**state["config"])
    model = build_model(config).to(device)
    model.load_state_dict(state["model_state_dict"])
    return model.eval(), state, config


def verify_experiment(experiment_id, checkpoint=None, data_dir=None):
    root = Path(__file__).resolve().parents[3]
    exp_dir = root / "experiments" / experiment_id / "seed-42"
    run_path = exp_dir / "run.json"
    if not run_path.exists():
        raise FileNotFoundError(f"缺少 {run_path}")

    run_info = json.loads(run_path.read_text(encoding="utf-8"))
    ckpt_path = Path(checkpoint) if checkpoint else exp_dir / "best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"缺少检查点 {ckpt_path}")

    actual_sha = sha256(ckpt_path)
    if run_info.get("checkpoint_sha256") and actual_sha != run_info["checkpoint_sha256"]:
        raise ValueError(
            f"{experiment_id} 检查点 SHA-256 不匹配: {actual_sha} != {run_info['checkpoint_sha256']}"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, state, config = load_checkpoint(ckpt_path, device)
    if data_dir:
        config.data_dir = data_dir

    data = build_dataloaders_d(config, include_test=True)
    criterion = nn.CrossEntropyLoss().to(device)

    val = evaluate(model, data["val_loader"], criterion, device)
    test = evaluate(model, data["test_loader"], criterion, device)

    val_metrics = compute_metrics(val["y_true"], val["y_pred"], data["classes"])
    test_metrics = compute_metrics(test["y_true"], test["y_pred"], data["classes"])

    saved_metrics = json.loads((exp_dir / "metrics.json").read_text(encoding="utf-8"))
    if abs(test_metrics["accuracy"] - saved_metrics["accuracy"]) > 1e-9:
        raise ValueError(f"{experiment_id} 测试 accuracy 与 metrics.json 不一致")
    if abs(test_metrics["macro_f1"] - saved_metrics["macro_f1"]) > 1e-9:
        raise ValueError(f"{experiment_id} 测试 macro_f1 与 metrics.json 不一致")

    print(
        f"PASS {experiment_id} epoch={state['selected_epoch']} "
        f"val={len(data['val_loader'].dataset)} test={len(data['test_loader'].dataset)} "
        f"accuracy={test_metrics['accuracy']:.2%} macro-F1={test_metrics['macro_f1']:.2%}"
    )
    return test_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", choices=["T1", "S1"], required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--data-dir", default=None)
    args = parser.parse_args()
    verify_experiment(args.experiment, args.checkpoint, args.data_dir)


if __name__ == "__main__":
    main()