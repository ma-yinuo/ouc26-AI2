"""独立评价已冻结的 E0 检查点。运行 python test.py，不训练、不调参。"""
import argparse
import csv
import json
from pathlib import Path

import sklearn
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from config import Config
from main import load_checkpoint, setup_device_and_seed
from records import PROJECT, prediction_rows, sha256, write_csv, write_json
from train import build_criterion, evaluate
from transforms import build_transforms

RESULTS = PROJECT.parent / "experiments/E0/seed-42"


def compute_metrics(y_true, y_pred, class_names):
    """按完整类别编号计算逐类指标及宏平均。混淆矩阵行是真实类别，列是预测类别。"""
    labels = list(range(len(class_names)))
    if len(y_true) == 0 or len(y_true) != len(y_pred):
        raise ValueError("真实和预测标签应等长且非空")
    if (set(y_true) | set(y_pred)) - set(labels):
        raise ValueError("标签超出类别编号范围")
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    per_class = {
        name: {"precision": float(precision[i]), "recall": float(recall[i]),
               "f1": float(f1[i]), "support": int(support[i])}
        for i, name in enumerate(class_names)
    }
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision.mean()), "recall": float(recall.mean()),
        "macro_f1": float(f1.mean()), "average": "macro", "zero_division": 0,
        "class_names": list(class_names), "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def evaluate_test(model, test_loader, criterion, device, class_names):
    """复用训练阶段的评价函数，不打乱图片顺序，保留三类概率。"""
    if list(class_names) != test_loader.dataset.classes:
        raise ValueError("类别顺序和测试集不一致")
    scores = evaluate(model, test_loader, criterion, device)
    metrics = compute_metrics(scores["y_true"], scores["y_pred"], class_names)
    metrics["loss"] = scores["loss"]
    return metrics, prediction_rows(test_loader, scores)


def verify_samples(dataset, manifest, expected_hash):
    """逐张匹配第一部分清单，防止测试集换图、漏图或标签错位。"""
    if sha256(manifest) != expected_hash:
        raise ValueError("清单与训练记录中的摘要不同，请核对文件版本和换行符")
    with manifest.open(encoding="utf-8", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["split"] == "test"]
    if len(rows) != len(dataset):
        raise ValueError("测试集数量与清单不一致")
    for (name, label), row in zip(dataset.samples, rows):
        path = Path(name)
        if (path.relative_to(Path(dataset.root).parent).as_posix() != row["path"]
                or label != int(row["class_idx"]) or sha256(path) != row["sha256"]):
            raise ValueError(f"样本与清单不一致 {path.name}")


def summary_row(config, run, metrics):
    """按小组总表的列顺序导出一行 E0 结果。"""
    return {
        "experiment_id": "E0", "owner": "B", "seed": config.seed, "model": "SimpleCNN",
        "augmentation": "none", "batchnorm": False, "dropout": 0, "scheduler": "none",
        "sampler": "none", "epochs": config.epochs, "selected_epoch": run["selected_epoch"],
        "val_accuracy": run["val_accuracy"], "test_accuracy": metrics["accuracy"],
        "macro_precision": metrics["precision"], "macro_recall": metrics["recall"],
        "macro_f1": metrics["macro_f1"],
        **{f"recall_{c}": metrics["per_class"][c]["recall"] for c in metrics["class_names"]},
        "parameters": run["parameters"], "training_seconds": run["training_seconds"],
        "hardware": run["hardware"], "git_commit": run["git_commit"],
        "artifact_path": "lab3/experiments/E0/seed-42/",
    }


def run_test(checkpoint, output):
    run = json.loads((RESULTS / "run.json").read_text(encoding="utf-8"))
    if sha256(checkpoint) != run["checkpoint_sha256"]:
        raise ValueError("仅评价与 E0 训练记录匹配的冻结权重")
    device = setup_device_and_seed(Config(device=run["device"], seed=run["seed"]))
    model, state = load_checkpoint(checkpoint, device)
    for field in ("selected_epoch", "val_loss", "val_accuracy", "class_to_idx"):
        if state[field] != run[field]:
            raise ValueError(f"权重和训练记录的 {field} 不一致")
    config = Config(**state["config"])
    _, transform = build_transforms(config)
    dataset = ImageFolder(PROJECT / config.data_dir / "test", transform=transform)
    if dataset.class_to_idx != state["class_to_idx"]:
        raise ValueError("测试集与模型的类别编号不一致")
    verify_samples(dataset, RESULTS / "data_manifest.csv", run["manifest_sha256"])
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=False)
    criterion = build_criterion(config, None, device)
    metrics, predictions = evaluate_test(model, loader, criterion, device, dataset.classes)
    metrics.update(test_samples=len(dataset), selected_epoch=state["selected_epoch"],
                   checkpoint_sha256=run["checkpoint_sha256"], sklearn_version=sklearn.__version__)
    matrix = [
        {"true_label": c, **dict(zip(dataset.classes, row))}
        for c, row in zip(dataset.classes, metrics["confusion_matrix"])
    ]
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "metrics.json", metrics)
    write_csv(output / "predictions.csv", predictions)
    write_csv(output / "confusion_matrix.csv", matrix)
    write_csv(output / "summary.csv", [summary_row(config, run, metrics)])
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="只评价已冻结的 E0 模型")
    parser.add_argument("--checkpoint", type=Path, default=PROJECT / "outputs/E0/seed-42/best.pt")
    parser.add_argument("--output", type=Path, default=PROJECT / "outputs/E0/seed-42/evaluation")
    args = parser.parse_args()
    run_test(args.checkpoint, args.output)
