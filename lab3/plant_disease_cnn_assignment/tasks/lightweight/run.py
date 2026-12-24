"""L1 独立训练与冻结检查点评价；复用 B 的函数，不运行 E0。"""
import argparse
import csv
from dataclasses import asdict, fields
import json
import math
from pathlib import Path

import torch

from config import Config
from data import build_dataloaders
from main import setup_device_and_seed
from models.optimized_cnn import OptimizedCNN
from records import PROJECT, prediction_rows, run_info, sha256, write_csv, write_json
from test import evaluate_test, summary_row
from train import build_criterion, build_optimizer_and_scheduler, evaluate, fit
from visualize import plot_confusion_matrix, plot_history, plot_prediction_examples

BASELINE = PROJECT.parent / "experiments/E0/seed-42"
RESULTS = PROJECT.parent / "experiments/L1/seed-42"
CHECKPOINT = PROJECT / "outputs/L1/seed-42/best.pt"


def frozen_config():
    raw = json.loads((BASELINE / "config.json").read_text(encoding="utf-8"))
    config = Config(**{f.name: raw[f.name] for f in fields(Config) if f.name in raw})
    config.model_name = "optimized"
    return config


def verify_manifest(config, splits):
    """逐字节核对所需划分，训练阶段不读取测试图片。"""
    baseline_run = json.loads((BASELINE / "run.json").read_text(encoding="utf-8"))
    manifest = BASELINE / "data_manifest.csv"
    if sha256(manifest) != baseline_run["manifest_sha256"]:
        raise ValueError("E0 数据清单 SHA-256 不匹配")
    with manifest.open(encoding="utf-8", newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if r["split"] in splits]
    root = PROJECT / config.data_dir
    counts = {}
    for row in rows:
        path = root / row["path"]
        if sha256(path) != row["sha256"]:
            raise ValueError(f"图片不符合 E0 清单: {row['path']}")
        counts[row["split"]] = counts.get(row["split"], 0) + 1
    expected = {"train": 1034, "val": 133, "test": 128}
    if counts != {s: expected[s] for s in splits}:
        raise ValueError(f"划分数量不符合 E0: {counts}")
    return baseline_run


def load_l1_checkpoint(path, device):
    state = torch.load(path, map_location=device, weights_only=True)
    if state["experiment_id"] != "L1":
        raise ValueError("只接收 L1 检查点")
    model = OptimizedCNN(num_classes=state["config"]["num_classes"]).to(device)
    model.load_state_dict(state["model_state_dict"], strict=True)
    return model.eval(), state


def make_summary(config, info, metrics):
    return {**summary_row(config, info, metrics), "experiment_id": "L1", "owner": "组长",
            "model": "OptimizedCNN", "artifact_path": "lab3/experiments/L1/seed-42/"}


def train_l1():
    config = frozen_config()
    baseline_run = verify_manifest(config, {"train", "val"})
    if RESULTS.exists() or CHECKPOINT.parent.exists():
        raise FileExistsError("L1 正式目录已存在，停止以避免覆盖；复核请使用 evaluate")
    device = setup_device_and_seed(config)
    data = build_dataloaders(config, include_test=False)
    if len(data["train_loader"].dataset) != 1034 or len(data["val_loader"].dataset) != 133:
        raise ValueError("训练或验证集含清单以外的样本")
    if data["class_to_idx"] != baseline_run["class_to_idx"]:
        raise ValueError("类别映射与 E0 不一致")
    model = OptimizedCNN(config.num_classes).to(device)
    criterion = build_criterion(config, data["train_class_counts"], device)
    optimizer, scheduler = build_optimizer_and_scheduler(model, config)
    RESULTS.mkdir(parents=True)
    CHECKPOINT.parent.mkdir(parents=True)
    info = run_info(config, device, data)
    info.update(experiment_id="L1", owner="组长", baseline_source_commit="c9daad92294086716b2a7497a06481f0e8b920ef",
                trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                baseline_checkpoint_sha256=baseline_run["checkpoint_sha256"],
                test_used_for_selection=False)
    own_files = ["models/optimized_cnn.py", "tasks/lightweight/run.py"]
    info["source_sha256"].update({name: sha256(PROJECT / name) for name in own_files})
    write_json(RESULTS / "config.json", asdict(config))
    write_json(RESULTS / "run.json", info)
    try:
        result = fit(model, data["train_loader"], data["val_loader"], criterion,
                     optimizer, scheduler, config, device)
        write_csv(RESULTS / "history.csv", result["history"])
        best = {k: result[k] for k in ("selected_epoch", "val_loss", "val_accuracy")}
        torch.save({**best, "experiment_id": "L1", "config": asdict(config),
                    "class_to_idx": data["class_to_idx"],
                    "model_state_dict": result["model"].state_dict()}, CHECKPOINT)
        reloaded, state = load_l1_checkpoint(CHECKPOINT, device)
        val = evaluate(reloaded, data["val_loader"], criterion, device)
        if (not math.isclose(val["loss"], state["val_loss"], rel_tol=1e-5, abs_tol=1e-7)
                or val["accuracy"] != state["val_accuracy"]):
            raise ValueError("重载 L1 的验证结果不一致")
        write_csv(RESULTS / "validation_predictions.csv", prediction_rows(data["val_loader"], val))
        info.update(best, status="validation_verified", parameters=result["parameters"],
                    training_seconds=result["training_seconds"], checkpoint_sha256=sha256(CHECKPOINT))
    except Exception as error:
        info.update(status="failed", error=str(error))
        raise
    finally:
        write_json(RESULTS / "run.json", info)
    print(json.dumps(info, ensure_ascii=False, indent=2), flush=True)


def evaluate_l1(checkpoint, output):
    info = json.loads((RESULTS / "run.json").read_text(encoding="utf-8"))
    if sha256(checkpoint) != info["checkpoint_sha256"]:
        raise ValueError("L1 检查点 SHA-256 不匹配")
    device = setup_device_and_seed(frozen_config())
    model, state = load_l1_checkpoint(checkpoint, device)
    config = Config(**state["config"])
    verify_manifest(config, {"test"})
    data = build_dataloaders(config)
    if len(data["test_loader"].dataset) != 128:
        raise ValueError("测试集含清单以外的样本")
    if data["class_to_idx"] != state["class_to_idx"]:
        raise ValueError("L1 测试类别映射不一致")
    criterion = build_criterion(config, data["train_class_counts"], device)
    metrics, predictions = evaluate_test(model, data["test_loader"], criterion, device, data["classes"])
    metrics.update(test_samples=len(predictions), selected_epoch=state["selected_epoch"],
                   checkpoint_sha256=info["checkpoint_sha256"])
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "metrics.json", metrics)
    write_csv(output / "predictions.csv", predictions)
    write_csv(output / "confusion_matrix.csv", [
        {"true_label": c, **dict(zip(data["classes"], row))}
        for c, row in zip(data["classes"], metrics["confusion_matrix"])])
    write_csv(output / "summary.csv", [make_summary(config, info, metrics)])
    with (RESULTS / "history.csv").open(encoding="utf-8", newline="") as handle:
        history = list(csv.DictReader(handle))
    figures = output / "figures"
    plot_history(history, figures / "history.png", experiment_id="L1", seed=config.seed)
    plot_confusion_matrix(metrics["confusion_matrix"], data["classes"], figures / "confusion_matrix.png",
                          experiment_id="L1", seed=config.seed)
    for correct, name in ((True, "correct"), (False, "wrong")):
        plot_prediction_examples(predictions, data["classes"], figures / f"examples-{name}.png",
                                 correct=correct, data_dir=PROJECT / config.data_dir,
                                 experiment_id="L1", seed=config.seed)
    if output.resolve() == RESULTS.resolve():
        info.update(status="test_completed", test_samples=len(predictions),
                    evaluation_sha256={name: sha256(PROJECT / name)
                                       for name in ["test.py", "visualize.py", "tasks/lightweight/run.py"]})
        write_json(RESULTS / "run.json", info)
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("train", help="按冻结 E0 设置从头训练一次 L1，不评价测试集")
    test = sub.add_parser("evaluate", help="只评价冻结 L1 检查点并绘图，不训练")
    test.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    test.add_argument("--output", type=Path, default=RESULTS)
    args = parser.parse_args()
    if args.command == "train":
        train_l1()
    else:
        evaluate_l1(args.checkpoint, args.output)


if __name__ == "__main__":
    main()
