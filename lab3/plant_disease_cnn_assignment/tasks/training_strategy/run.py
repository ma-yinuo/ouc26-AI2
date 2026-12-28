"""D：运行 T1/S1 实验并输出指标、逐图预测和检查点。"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from data import build_dataloaders
from models import build_model
from records import prediction_rows, sha256, write_csv, write_json
from transforms import build_transforms
from tasks.training_strategy.configs import experiment_config


def build_weighted_sampler(train_dataset):
    counts = Counter(train_dataset.targets)
    n_classes = len(train_dataset.classes)
    class_weights = [1.0 / counts[i] for i in range(n_classes)]
    sample_weights = [class_weights[t] for t in train_dataset.targets]
    return WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.double),
        num_samples=len(train_dataset),
        replacement=True,
    )


def build_dataloaders_d(config, include_test=True):
    # 复用 B 的 build_dataloaders 会走 build_custom_sampler，当前是 NotImplementedError。
    # 所以 D 自己建 dataset，但保持与 B/C 相同的变换和类别顺序。
    root = Path(__file__).resolve().parents[2] / config.data_dir
    train_tf, eval_tf = build_transforms(config)
    train = datasets.ImageFolder(root / "train", transform=train_tf)
    val = datasets.ImageFolder(root / "val", transform=eval_tf)
    test = datasets.ImageFolder(root / "test", transform=eval_tf) if include_test else None

    if set(train.classes) != {"angular_leaf_spot", "bean_rust", "healthy"}:
        raise ValueError(f"训练集类别不符合 Beans 定义 {train.classes}")

    generator = None
    if config.seed is not None:
        generator = torch.Generator().manual_seed(config.seed)

    sampler = None
    if config.sampler_strategy == "weighted":
        sampler = build_weighted_sampler(train)
    elif config.sampler_strategy is not None:
        raise ValueError(f"未知采样策略: {config.sampler_strategy}")

    train_loader = DataLoader(
        train, batch_size=config.batch_size, shuffle=sampler is None,
        sampler=sampler, generator=generator, drop_last=False,
    )
    val_loader = DataLoader(val, batch_size=config.batch_size, shuffle=False)
    test_loader = DataLoader(test, batch_size=config.batch_size, shuffle=False) if include_test else None

    counts = Counter(train.targets)
    return {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "classes": train.classes,
        "class_to_idx": train.class_to_idx,
        "train_class_counts": [counts[i] for i in range(config.num_classes)],
    }


def build_optimizer_and_scheduler(model, config):
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    scheduler = None
    if config.scheduler_name == "reduce_lr":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=2, min_lr=1e-5
        )
    elif config.scheduler_name is not None:
        raise ValueError(f"未知调度器: {config.scheduler_name}")
    return optimizer, scheduler


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    loss_sum = 0.0
    correct = count = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        n = labels.size(0)
        loss_sum += loss.item() * n
        correct += (logits.detach().argmax(dim=1) == labels).sum().item()
        count += n
    return {"loss": loss_sum / count, "accuracy": correct / count}


@torch.inference_mode()
def evaluate(model, loader, criterion, device):
    model.eval()
    loss_sum = 0.0
    y_true, y_pred, y_prob = [], [], []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss_sum += criterion(logits, labels).item() * labels.size(0)
        y_true.extend(labels.tolist())
        y_pred.extend(logits.argmax(dim=1).tolist())
        y_prob.extend(logits.softmax(dim=1).tolist())

    correct = sum(t == p for t, p in zip(y_true, y_pred))
    return {
        "loss": loss_sum / len(y_true),
        "accuracy": correct / len(y_true),
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob": y_prob,
    }


def fit(model, train_loader, val_loader, criterion, optimizer, scheduler, config, device):
    history = []
    best_loss = float("inf")
    selected_epoch = 0
    best_state = None
    no_improve = 0

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = perf_counter()

    for epoch in range(1, config.epochs + 1):
        lr = optimizer.param_groups[0]["lr"]
        train = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val = evaluate(model, val_loader, criterion, device)
        history.append({
            "epoch": epoch,
            "train_loss": train["loss"],
            "val_loss": val["loss"],
            "train_accuracy": train["accuracy"],
            "val_accuracy": val["accuracy"],
            "learning_rate": lr,
        })
        print(
            f"Epoch {epoch:02}/{config.epochs}  "
            f"train {train['loss']:.5f} / {train['accuracy']:.2%}  "
            f"val {val['loss']:.5f} / {val['accuracy']:.2%}  lr {lr:.2e}",
            flush=True,
        )

        if scheduler is not None:
            scheduler.step(val["loss"])

        if val["loss"] < best_loss:
            best_loss = val["loss"]
            selected_epoch = epoch
            best_state = deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if config.early_stopping_patience and no_improve >= config.early_stopping_patience:
                print(f"Early stopping at epoch {epoch}", flush=True)
                break

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    seconds = perf_counter() - start
    model.load_state_dict(best_state)
    model.eval()
    return {
        "model": model,
        "history": history,
        "selected_epoch": selected_epoch,
        "val_loss": best_loss,
        "val_accuracy": history[selected_epoch - 1]["val_accuracy"],
        "parameters": sum(p.numel() for p in model.parameters()),
        "training_seconds": seconds,
    }


def compute_metrics(y_true, y_pred, class_names):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    per_class = {}
    for i, name in enumerate(class_names):
        per_class[name] = {
            "precision": precision_score(y_true, y_pred, labels=[i], average="macro", zero_division=0),
            "recall": recall_score(y_true, y_pred, labels=[i], average="macro", zero_division=0),
            "f1": f1_score(y_true, y_pred, labels=[i], average="macro", zero_division=0),
            "support": int(sum(1 for t in y_true if t == i)),
        }
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "class_names": class_names,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def test_predictions(loader, evaluation, class_names):
    dataset = loader.dataset
    root = Path(dataset.root).parent
    rows = []
    for i, (name, label) in enumerate(dataset.samples):
        probs = evaluation["y_prob"][i]
        pred = evaluation["y_pred"][i]
        rows.append({
            "path": Path(name).relative_to(root).as_posix(),
            "true_label": label,
            "pred_label": pred,
            "confidence": probs[pred],
            **{f"prob_{c}": probs[j] for j, c in enumerate(class_names)},
        })
    return rows


def run_experiment(experiment_id, data_dir_override=None):
    config = experiment_config(experiment_id)
    if data_dir_override:
        config.data_dir = data_dir_override

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if config.seed is not None:
        torch.manual_seed(config.seed)
        np.random.seed(config.seed)

    out_dir = Path(__file__).resolve().parents[3] / "experiments" / experiment_id / f"seed-{config.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "config.json", {**asdict(config), "device": str(device), "experiment_id": experiment_id, "owner": "D"})

    data = build_dataloaders_d(config, include_test=True)
    model = build_model(config).to(device)
    criterion = nn.CrossEntropyLoss().to(device)
    optimizer, scheduler = build_optimizer_and_scheduler(model, config)

    result = fit(model, data["train_loader"], data["val_loader"], criterion,
                 optimizer, scheduler, config, device)

    write_csv(out_dir / "history.csv", result["history"])

    val_eval = evaluate(model, data["val_loader"], criterion, device)
    val_metrics = compute_metrics(val_eval["y_true"], val_eval["y_pred"], data["classes"])
    write_csv(out_dir / "validation_predictions.csv", prediction_rows(data["val_loader"], val_eval))

    test_eval = evaluate(model, data["test_loader"], criterion, device)
    test_metrics = compute_metrics(test_eval["y_true"], test_eval["y_pred"], data["classes"])
    write_csv(out_dir / "predictions.csv", test_predictions(data["test_loader"], test_eval, data["classes"]))
    write_json(out_dir / "metrics.json", test_metrics)

    cm = test_metrics["confusion_matrix"]
    cm_rows = [{"true": data["classes"][i], **{data["classes"][j]: cm[i][j] for j in range(len(data["classes"]))}}
               for i in range(len(data["classes"]))]
    write_csv(out_dir / "confusion_matrix.csv", cm_rows)

    best_path = out_dir / "best.pt"
    torch.save({
        "selected_epoch": result["selected_epoch"],
        "val_loss": result["val_loss"],
        "val_accuracy": result["val_accuracy"],
        "config": asdict(config),
        "class_to_idx": data["class_to_idx"],
        "model_state_dict": result["model"].state_dict(),
    }, best_path)

    run_info = {
        "experiment_id": experiment_id,
        "owner": "D",
        "seed": config.seed,
        "status": "completed",
        "parameters": result["parameters"],
        "training_seconds": result["training_seconds"],
        "selected_epoch": result["selected_epoch"],
        "val_loss": result["val_loss"],
        "val_accuracy": result["val_accuracy"],
        "checkpoint_sha256": sha256(best_path),
        "train_samples": len(data["train_loader"].dataset),
        "val_samples": len(data["val_loader"].dataset),
        "test_samples": len(data["test_loader"].dataset),
        "train_class_counts": data["train_class_counts"],
    }
    write_json(out_dir / "run.json", run_info)

    print(json.dumps({
        "experiment": experiment_id,
        "selected_epoch": result["selected_epoch"],
        "val_accuracy": result["val_accuracy"],
        "test_accuracy": test_metrics["accuracy"],
        "test_macro_f1": test_metrics["macro_f1"],
        "training_seconds": result["training_seconds"],
        "parameters": result["parameters"],
    }, ensure_ascii=False, indent=2))
    return run_info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", choices=["T1", "S1", "all"], default="all")
    parser.add_argument("--data-dir", default=None)
    args = parser.parse_args()

    if args.experiment == "all":
        for exp_id in ("T1", "S1"):
            run_experiment(exp_id, args.data_dir)
    else:
        run_experiment(args.experiment, args.data_dir)


if __name__ == "__main__":
    main()