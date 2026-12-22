"""根据训练记录和预测结果绘图。"""
from pathlib import Path


def plot_history(history, output_path, experiment_id="E0", seed=42):
    """从 fit 返回的记录或 csv.DictReader 行列表绘制损失和准确率。"""
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    epochs = [int(row["epoch"]) for row in history]
    best = min(range(len(history)), key=lambda i: (float(history[i]["val_loss"]), epochs[i]))
    fig = Figure(figsize=(11, 4.5), dpi=160, facecolor="white")
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=.075, right=.972, top=.73, bottom=.16, wspace=.24)
    fig.text(.075, .9, f"{experiment_id}   /   Seed {seed}", fontsize=15, weight="bold", color="#142f45")
    fig.text(.972, .9, f"Lowest validation loss   /   Epoch {epochs[best]}",
             ha="right", fontsize=11, color="#344b61")
    for ax, metric, title in zip(axes, ["loss", "accuracy"], ["Cross-entropy loss", "Accuracy"]):
        ax.set_title(title, loc="left", pad=11, fontsize=12, weight="bold", color="#142f45")
        ax.set_xlabel("Epoch", labelpad=6)
        ax.set_xticks(epochs)
        ax.spines[["right", "top", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#b7c6cc")
        ax.tick_params(length=0, colors="#3e5261", pad=6)
        ax.grid(axis="y", color="#d9e3e8", linewidth=.7)
        ax.axvline(epochs[best], color="#728997", linestyle="--", linewidth=1)
        for split, name, color, marker in (("train", "Training", "#1758a2", "o"),
                                           ("val", "Validation", "#be4b13", "s")):
            values = [float(row[f"{split}_{metric}"]) for row in history]
            ax.plot(epochs, values, marker=marker, label=name, color=color, linewidth=2, markersize=4)
            if split == "val":
                ax.scatter(epochs[best], values[best], s=98, facecolors="none",
                           edgecolors=color, linewidths=1.5, zorder=4)
        if metric == "accuracy":
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.margins(y=.12)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="center", bbox_to_anchor=(.44, .915),
               ncol=2, frameon=False)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)


def _label(name):
    return name.replace("_", " ").capitalize()


def plot_confusion_matrix(matrix, class_names, output_path, experiment_id="E0", seed=42):
    """原始计数为主，每个格子另标真实类别内部的百分比。"""
    import numpy as np
    from matplotlib.figure import Figure
    from matplotlib.colors import LinearSegmentedColormap

    counts = np.asarray(matrix, dtype=int)
    names = [_label(name) for name in class_names]
    n = len(names)
    if counts.shape != (n, n):
        raise ValueError("矩阵尺寸与类别数量不一致")
    fig = Figure(figsize=(7.6, 6.0), dpi=160, facecolor="white")
    fig.text(.055, .92, "Test confusion matrix", fontsize=16, weight="bold", color="#142f45")
    fig.text(.955, .925, f"{experiment_id}   /   Seed {seed}", ha="right", fontsize=11, color="#344b61")
    fig.text(.055, .855, f"{counts.sum()} images     ·     Count and percentage within each true class",
             fontsize=10.5, color="#435d70")
    ax = fig.add_axes([.275, .17, .69, .62])
    cmap = LinearSegmentedColormap.from_list("count", ["#f3f8fc", "#8fc5e0", "#134d83"])
    ax.imshow(counts, cmap=cmap, vmin=0, vmax=max(1, counts.max()), aspect="auto")
    ax.set_xticks(range(n), labels=names)
    ax.set_yticks(range(n), labels=names)
    ax.set_xlabel("Predicted class", labelpad=12, weight="bold", color="#142f45")
    ax.set_ylabel("True class", labelpad=10, weight="bold", color="#142f45")
    ax.tick_params(length=0, pad=9, colors="#24435a", labelsize=10)
    for side in ax.spines.values():
        side.set_visible(False)
    for i in range(n):
        if i:
            ax.axhline(i - .5, color="white", lw=2)
            ax.axvline(i - .5, color="white", lw=2)
        total = counts[i].sum()
        for j, count in enumerate(counts[i]):
            color = "white" if count > .65 * counts.max() else "#123650"
            ax.text(j, i - .095, str(count), color=color, ha="center", va="center",
                    fontsize=21, weight="bold")
            pct = f"{count / total:.1%}" if total else "–"
            ax.text(j, i + .19, pct, color=color, ha="center", va="center", fontsize=11)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)


def _select_examples(predictions, correct, max_images):
    """按真实类别轮流取样。正例覆盖高、中、低分，错例覆盖各误判方向。"""
    groups = {}
    for row in predictions:
        true, pred = int(row["true_label"]), int(row["pred_label"])
        if (true == pred) == correct:
            groups.setdefault(true, []).append(row)
    ordered = []
    for label in sorted(groups):
        rows = sorted(groups[label], key=lambda r: (-float(r["confidence"]), r["path"]))
        if correct:
            indices = [0, len(rows) // 2, len(rows) - 1]
        else:
            seen = set()
            indices = []
            for i, row in enumerate(rows):
                if row["pred_label"] not in seen:
                    indices.append(i)
                    seen.add(row["pred_label"])
            indices.append(len(rows) - 1)
        indices = list(dict.fromkeys(indices))
        ordered.append([rows[i] for i in indices] + [r for i, r in enumerate(rows) if i not in indices])
    picked = []
    while len(picked) < max_images and any(ordered):
        for group in ordered:
            if group and len(picked) < max_images:
                picked.append(group.pop(0))
    return sorted(picked, key=lambda r: int(r["true_label"]))


def plot_prediction_examples(predictions, class_names, output_path, correct=False, max_images=9,
                             *, data_dir=None, experiment_id="E0", seed=42):
    """直接展示原图，用真实类别和文件编号定位 predictions.csv 中的样本。"""
    from matplotlib.figure import Figure
    from PIL import Image

    chosen = _select_examples(predictions, correct, max_images)
    if not chosen:
        print("没有符合条件的样本，跳过", output_path)
        return
    root = Path(data_dir) if data_dir else Path(__file__).resolve().parent / "datasets/beans"
    cols = min(3, len(chosen))
    rows = (len(chosen) + cols - 1) // cols
    width, height = 10.5, 1.05 + rows * 3.69
    fig = Figure(figsize=(width, height), dpi=145, facecolor="white")
    title = "Correct predictions" if correct else "Misclassified leaves"
    accent = "#126551" if correct else "#b14215"
    fig.text(.046, 1 - .42 / height, title, fontsize=17, color="#142f45", weight="bold")
    fig.text(.954, 1 - .40 / height, f"{experiment_id}   /   Seed {seed}   /   Test",
             ha="right", fontsize=11, color="#344b61")
    fig.text(.046, 1 - .72 / height, "Image ID within true class     ·     Prediction and model confidence",
             fontsize=11, color="#486074")
    for i, row in enumerate(chosen):
        top = height - .94 - (i // cols) * 3.69
        left = .48 + (i % cols) * 3.25
        ax = fig.add_axes([left / width, (top - 3.0) / height, 3.0 / width, 3.0 / height])
        path = root / row["path"]
        with Image.open(path) as image:
            ax.imshow(image.convert("RGB"))
        ax.axis("off")
        true = _label(class_names[int(row["true_label"])])
        pred = _label(class_names[int(row["pred_label"])])
        sample = path.stem.split(".")[-1]
        fig.text(left / width, (top - 3.21) / height, f"True: {true}  ·  #{sample}",
                 color="#142f45", weight="bold", fontsize=10.4)
        fig.text(left / width, (top - 3.43) / height, f"Pred: {pred}  ({float(row['confidence']):.2%})",
                 color=accent, fontsize=10.4)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)


if __name__ == "__main__":
    import argparse
    import csv
    import json

    folder = Path(__file__).resolve().parent.parent / "experiments/E0/seed-42"
    parser = argparse.ArgumentParser(description="从已保存的实验记录绘图，无需重训或重新推理")
    parser.add_argument("--results", type=Path, default=folder, help="metrics.json 和 predictions.csv 所在目录")
    parser.add_argument("--output", type=Path, help="图表目录，默认保存到结果目录下的 figures")
    args = parser.parse_args()
    figures = args.output or args.results / "figures"
    with (folder / "history.csv").open(encoding="utf-8") as f:
        plot_history(list(csv.DictReader(f)), figures / "history.png")
    if (args.results / "metrics.json").exists():
        metrics = json.loads((args.results / "metrics.json").read_text(encoding="utf-8"))
        names = metrics["class_names"]
        with (args.results / "predictions.csv").open(encoding="utf-8") as f:
            predictions = list(csv.DictReader(f))
        plot_confusion_matrix(metrics["confusion_matrix"], names, figures / "confusion_matrix.png")
        for correct, filename in [(True, "examples-correct.png"), (False, "examples-wrong.png")]:
            plot_prediction_examples(predictions, names, figures / filename, correct=correct)
    print(figures)
