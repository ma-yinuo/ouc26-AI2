"""D：绘制训练曲线、混淆矩阵和错分样本。"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def load_history(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_history(history, output_path):
    epochs = [int(r["epoch"]) for r in history]
    train_loss = [float(r["train_loss"]) for r in history]
    val_loss = [float(r["val_loss"]) for r in history]
    train_acc = [float(r["train_accuracy"]) for r in history]
    val_acc = [float(r["val_accuracy"]) for r in history]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, train_loss, label="train loss")
    axes[0].plot(epochs, val_loss, label="val loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss")
    axes[0].legend()

    axes[1].plot(epochs, train_acc, label="train acc")
    axes[1].plot(epochs, val_acc, label="val acc")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Accuracy")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close(fig)


def plot_confusion_matrix(matrix, class_names, output_path):
    matrix = np.array(matrix)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix (counts)")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center", color="black")
    fig.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close(fig)


def plot_examples(predictions, class_names, data_root, output_path, correct=True, max_images=9):
    selected = [p for p in predictions if (p["true_label"] == p["pred_label"]) == correct][:max_images]
    if not selected:
        fig, ax = plt.subplots(figsize=(4, 3))
        ax.text(0.5, 0.5, "No samples", ha="center", va="center")
        ax.axis("off")
        plt.savefig(output_path)
        plt.close(fig)
        return

    cols = min(3, len(selected))
    rows = (len(selected) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
    axes = np.array(axes).reshape(-1)

    for ax, pred in zip(axes, selected):
        img_path = data_root / pred["path"]
        img = Image.open(img_path).convert("RGB")
        ax.imshow(img)
        t = class_names[pred["true_label"]]
        p = class_names[pred["pred_label"]]
        ax.set_title(f"T:{t}\nP:{p}", fontsize=8)
        ax.axis("off")

    for ax in axes[len(selected):]:
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close(fig)


def plot_experiment(experiment_id):
    root = Path(__file__).resolve().parents[3]
    exp_dir = root / "experiments" / experiment_id / "seed-42"
    data_root = Path(__file__).resolve().parents[2] / "datasets" / "beans"

    history = load_history(exp_dir / "history.csv")
    metrics = json.loads((exp_dir / "metrics.json").read_text(encoding="utf-8"))
    class_names = metrics["class_names"]

    plot_history(history, exp_dir / "history.png")
    plot_confusion_matrix(metrics["confusion_matrix"], class_names, exp_dir / "confusion_matrix.png")

    with (exp_dir / "predictions.csv").open(encoding="utf-8") as f:
        predictions = list(csv.DictReader(f))
    for p in predictions:
        p["true_label"] = int(p["true_label"])
        p["pred_label"] = int(p["pred_label"])
        p["confidence"] = float(p["confidence"])

    plot_examples(predictions, class_names, data_root, exp_dir / "correct_examples.png", correct=True)
    plot_examples(predictions, class_names, data_root, exp_dir / "wrong_examples.png", correct=False)
    print(f"{experiment_id} 图已输出到 {exp_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", choices=["T1", "S1", "all"], default="all")
    args = parser.parse_args()
    if args.experiment == "all":
        for exp_id in ("T1", "S1"):
            plot_experiment(exp_id)
    else:
        plot_experiment(args.experiment)


if __name__ == "__main__":
    main()