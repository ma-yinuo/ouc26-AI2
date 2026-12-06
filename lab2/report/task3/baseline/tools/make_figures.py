"""Task 3 基础实验图（成员 C）。

只读取 validate 已生成的 CSV，不训练模型、不接触测试集。
用法：python report/task3/baseline/tools/make_figures.py
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LAB2 = Path(__file__).resolve().parents[4]
BASE = LAB2 / "svm_project/results/task3"
EXT = LAB2 / "svm_project/results/task3_extended"
CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
COLOR = {"pixels": "#4C78A8", "hog": "#E45756"}
METRIC = {"accuracy": "Accuracy", "macro_f1": "Macro-F1"}


def load(path):
    """把 parameters 列展开成便于作图的列。"""
    df = pd.read_csv(path, encoding="utf-8-sig")
    configs = [json.loads(p) for p in df["parameters"]]
    df["feature"] = [c.get("feature") for c in configs]
    df["C"] = [c.get("C") for c in configs]
    df["gamma"] = [c.get("gamma") for c in configs]
    df["standardize"] = [c.get("standardize", False) for c in configs]
    return df


def fig_fixed(base, out):
    df = load(base / "feature_comparison.csv")
    x = np.arange(2)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for k, (metric, label) in enumerate(METRIC.items()):
        values = df[metric].to_numpy()
        bars = ax.bar(x + (k - 0.5) * 0.34, values - 0.75, 0.34, bottom=0.75,
                      label=label, color=["#4C78A8", "#E45756"],
                      alpha=1.0 if k else 0.62, edgecolor="white")
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.004, f"{value:.4f}",
                    ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Pixels (784-D)\nlinear, C={df.C[0]}",
                        f"HOG (1,296-D)\nlinear, C={df.C[1]}"])
    ax.set_ylim(0.75, 0.90)
    ax.set_ylabel("Validation score")
    ax.set_title("Fixed comparison: pixels vs HOG (8,000 train / 2,000 validation)")
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.text(0.01, 0.02, "y-axis truncated at 0.75", transform=ax.transAxes,
            fontsize=7, color="#666666")
    fig.tight_layout()
    fig.savefig(out / "feature_comparison.png", dpi=160)
    plt.close(fig)


def fig_search(base, out):
    df = load(base / "search_validation.csv")
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for feature in ["pixels", "hog"]:
        part = df[df.feature == feature].sort_values("C")
        ax.plot(part.C, part["macro_f1"], marker="o",
                color=COLOR[feature], label=f"{feature} + linear")
        for c, v in zip(part.C, part["macro_f1"]):
            ax.annotate(f"{v:.4f}", (c, v), textcoords="offset points", xytext=(0, 7),
                        ha="center", fontsize=7, color=COLOR[feature])
    best = df.loc[df["macro_f1"].idxmax()]
    ax.scatter([best.C], [best["macro_f1"]], s=110, facecolors="none",
               edgecolors="#54A24B", linewidths=1.6, zorder=5)
    ax.annotate("selected", (best.C, best["macro_f1"]), xytext=(12, -14),
                textcoords="offset points", fontsize=8, color="#54A24B")
    ax.set_xscale("log")
    ax.set_xticks([0.1, 1, 10]); ax.set_xticklabels(["0.1", "1", "10"])
    ax.set_xlabel("C (linear kernel)")
    ax.set_ylabel("Validation Macro-F1")
    ax.set_ylim(top=ax.get_ylim()[1] + 0.006)
    ax.set_title("Validation search: 6 candidates, same split and samples")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out / "parameter_search.png", dpi=160)
    plt.close(fig)


def fig_methods(ext, out):
    df = load(ext / "search_validation.csv")
    part = df[df.standardize].copy()
    labels = [f"C={c:g}, gamma={g}" for c, g in zip(part.C, part.gamma)]
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    y = np.arange(len(part))[::-1]
    bars = ax.barh(y, part["macro_f1"], 0.6, color="#72B7B2")
    for bar, value in zip(bars, part["macro_f1"]):
        ax.text(value + 0.002, bar.get_y() + bar.get_height() / 2, f"{value:.4f}",
                va="center", fontsize=8)
    ax.axvline(0.8507, color=COLOR["hog"], ls="--", lw=1.1,
               label="HOG C=1, fixed reference (0.8507)")
    ax.axvline(0.8768, color="#54A24B", ls=":", lw=1.3,
               label="HOG C=0.1, best linear (0.8768)")
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper center",
              bbox_to_anchor=(0.5, -0.2))
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlim(0.74, 0.90)
    ax.set_xlabel("Validation Macro-F1")
    ax.set_title("Task 2 methods on fashion: pixels + standardize + PCA(95%) + RBF",
                 fontsize=10)
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out / "method_candidates.png", dpi=160)
    plt.close(fig)


def fig_per_class(report, out):
    df = pd.read_csv(report / "results/per_class_validation.csv", encoding="utf-8-sig")
    order = ["baseline", "hog_reference", "selected"]
    display = {"baseline": "Pixels C=1", "hog_reference": "HOG C=1", "selected": "HOG C=0.1"}
    colors = {"baseline": "#B8C4D6", "hog_reference": "#E45756", "selected": "#4C78A8"}
    width = 0.26
    x = np.arange(len(CLASSES))
    fig, ax = plt.subplots(figsize=(9.6, 4.0))
    for k, model in enumerate(order):
        part = df[df.model == model].sort_values("class_id")
        ax.bar(x + (k - 1) * width, part["f1"], width, label=display[model],
               color=colors[model])
    ax.set_xticks(x); ax.set_xticklabels(CLASSES, rotation=35, ha="right", fontsize=8)
    ax.set_ylim(0.45, 1.03); ax.set_ylabel("Validation F1")
    ax.set_title("Per-class validation F1: pixels baseline, HOG reference, selected")
    ax.legend(frameon=False, ncol=3, fontsize=8, loc="upper center",
              bbox_to_anchor=(0.5, -0.22))
    ax.grid(axis="y", alpha=0.25); ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out / "per_class_f1.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--report-dir", type=Path, default=LAB2 / "report/task3/baseline")
    args = parser.parse_args()
    report = args.report_dir.resolve()
    out = report / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig_fixed(BASE, out)
    fig_search(BASE, out)
    fig_methods(EXT, out)
    fig_per_class(report, out)
    print("figures ->", out)
