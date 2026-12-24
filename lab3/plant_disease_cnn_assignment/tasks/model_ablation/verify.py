"""重载冻结权重，逐图复核所选实验的验证和测试结果。"""
import argparse
import csv
import hashlib
import io
import json
import math
import zipfile
from dataclasses import asdict
from pathlib import Path

import torch

from data import build_dataloaders
from records import prediction_rows, sha256
from test import evaluate_test
from train import build_criterion, evaluate

from .configs import ORDER, experiment_config
from .run import CHECKPOINT_ROOT, EXPERIMENT_ROOT, ZIP_ROOT, archive_name, load_experiment_checkpoint


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check_predictions(path, predictions):
    recorded = read_csv(path)
    if len(recorded) != len(predictions):
        raise ValueError(f"{path.name} 记录数应为 {len(predictions)}")
    for row, old in zip(predictions, recorded):
        if row.keys() != old.keys():
            raise ValueError(f"{path.name} 逐图字段不一致")
        for key, value in row.items():
            if key in ("path", "true_label", "pred_label"):
                matches = str(value) == old[key]
            else:
                matches = math.isclose(value, float(old[key]), rel_tol=1e-5, abs_tol=1e-6)
            if not matches:
                raise ValueError(f"{path.name} 中 {row['path']} 的 {key} 不一致")


def load_frozen(path, run, device):
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            if json.loads(archive.read("run.json")) != run:
                raise ValueError(f"{path.name} 内的运行记录与正式目录不一致")
            weights = archive.read("best.pt")
        digest = hashlib.sha256(weights).hexdigest()
        source = io.BytesIO(weights)
    else:
        digest = sha256(path)
        source = path
    if digest != run["checkpoint_sha256"]:
        raise ValueError(f"{path.name} 权重 SHA-256 与训练记录不一致")
    return load_experiment_checkpoint(source, device)


def verify_experiment(experiment_id, checkpoint=None, data_dir=None):
    config = experiment_config(experiment_id)
    relative = Path(experiment_id) / f"seed-{config.seed}"
    folder = EXPERIMENT_ROOT / relative
    run = json.loads((folder / "run.json").read_bytes())
    if checkpoint is None:
        checkpoint = CHECKPOINT_ROOT / relative / "best.pt"
        if not checkpoint.exists():
            checkpoint = ZIP_ROOT / archive_name(experiment_id, config.seed, run["selected_epoch"])
    device = torch.device("cpu")
    model, state = load_frozen(checkpoint, run, device)
    saved_config = json.loads((folder / "config.json").read_bytes())
    for key, value in asdict(config).items():
        if state["config"][key] != value or saved_config[key] != value:
            raise ValueError(f"{experiment_id} 配置 {key} 不一致")
    for key in ("experiment_id", "owner", "selected_epoch", "val_loss", "val_accuracy", "class_to_idx"):
        if state[key] != run[key]:
            raise ValueError(f"{experiment_id} 检查点字段 {key} 不一致")
    if run["experiment_id"] != experiment_id or run["owner"] != "C" or run["status"] != "test_completed":
        raise ValueError(f"{experiment_id} 正式运行记录标识或状态错误")

    history = read_csv(folder / "history.csv")
    if [int(r["epoch"]) for r in history] != list(range(1, config.epochs + 1)):
        raise ValueError(f"{experiment_id} 逐轮记录不完整")
    best = min(history, key=lambda row: float(row["val_loss"]))
    if any(float(best[key]) != run[field] for key, field in
           (("epoch", "selected_epoch"), ("val_loss", "val_loss"), ("val_accuracy", "val_accuracy"))):
        raise ValueError(f"{experiment_id} 检查点与最低验证损失轮次不符")

    if data_dir is not None:
        config.data_dir = str(data_dir.resolve())
    loaders = build_dataloaders(config, include_test=True)
    if loaders["class_to_idx"] != state["class_to_idx"]:
        raise ValueError(f"{experiment_id} 当前数据类别映射不一致")
    for split, field in (("train", "train_samples"), ("val", "validation_samples"), ("test", "test_samples")):
        if len(loaders[f"{split}_loader"].dataset) != run[field]:
            raise ValueError(f"{experiment_id} {split} 样本数与冻结记录不一致")
    criterion = build_criterion(config, loaders["train_class_counts"], device)
    val = evaluate(model, loaders["val_loader"], criterion, device)
    if not math.isclose(val["loss"], run["val_loss"], rel_tol=1e-5) or val["accuracy"] != run["val_accuracy"]:
        raise ValueError(f"{experiment_id} 重载后的验证结果不一致")
    check_predictions(folder / "validation_predictions.csv", prediction_rows(loaders["val_loader"], val))
    metrics, predictions = evaluate_test(model, loaders["test_loader"], criterion, device, loaders["classes"])
    check_predictions(folder / "predictions.csv", predictions)

    saved = json.loads((folder / "metrics.json").read_bytes())
    for key, value in metrics.items():
        matches = math.isclose(value, saved[key], rel_tol=1e-5) if key == "loss" else value == saved[key]
        if not matches:
            raise ValueError(f"{experiment_id} 测试指标 {key} 不一致")
    names = metrics["class_names"]
    matrix = read_csv(folder / "confusion_matrix.csv")
    if [r["true_label"] for r in matrix] != names or [
        [int(r[name]) for name in names] for r in matrix
    ] != metrics["confusion_matrix"]:
        raise ValueError(f"{experiment_id} 混淆矩阵 CSV 不一致")

    summary, = read_csv(folder / "summary.csv")
    expected = {
        "experiment_id": experiment_id, "owner": run["owner"], "git_commit": run["git_commit"],
        "seed": config.seed, "epochs": config.epochs, "selected_epoch": run["selected_epoch"],
        "parameters": sum(p.numel() for p in model.parameters()), "val_accuracy": val["accuracy"],
        "test_accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"],
        "macro_precision": metrics["precision"], "macro_recall": metrics["recall"],
        **{f"recall_{name}": metrics["per_class"][name]["recall"] for name in names},
    }
    for key, value in expected.items():
        if isinstance(value, float):
            matches = math.isclose(value, float(summary[key]), rel_tol=1e-9, abs_tol=1e-9)
        else:
            matches = str(value) == summary[key]
        if not matches:
            raise ValueError(f"{experiment_id} summary 的 {key} 不一致")
    print(f"PASS {experiment_id}  epoch={run['selected_epoch']}  "
          f"val={len(val['y_true'])}  test={len(predictions)}  "
          f"accuracy={metrics['accuracy']:.2%}  macro-F1={metrics['macro_f1']:.2%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=(*ORDER, "all"), default="all")
    parser.add_argument("--checkpoint", type=Path, help="单组的 best.pt 或原始权重 ZIP")
    parser.add_argument("--data-dir", type=Path, help="本机的 Beans 根目录，内含 train/val/test")
    args = parser.parse_args()
    if args.checkpoint and args.experiment == "all":
        parser.error("--checkpoint 需同时指定一个 --experiment")
    torch.set_num_threads(min(8, torch.get_num_threads()))
    for experiment_id in ORDER if args.experiment == "all" else (args.experiment,):
        verify_experiment(experiment_id, args.checkpoint, args.data_dir)


if __name__ == "__main__":
    main()
