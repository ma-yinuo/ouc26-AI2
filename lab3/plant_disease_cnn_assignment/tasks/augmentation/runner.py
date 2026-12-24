"""成员 A 的独立实验入口：E1（参考增强）与 A1（病斑保留温和增强）。

严格复用 B 冻结基础包（lab3-b-baseline）的 Config、build_dataloaders、
setup_device_and_seed、build_model、build_criterion、build_optimizer_and_scheduler、
fit、evaluate、evaluate_test、records 和 visualize；仅训练变换按 A 的配置变化。
A1 通过在本模块内临时绑定 B 的 build_custom_transforms 实现，不修改 B 的文件。

正式运行（从 plant_disease_cnn_assignment 目录执行）：
  python -m tasks.augmentation.runner --experiment E1
  python -m tasks.augmentation.runner --experiment A1
  python -m tasks.augmentation.runner --experiment all

合成自检（不写正式实验目录）：
  python -m tasks.augmentation.verify_pipeline

快捷小样本联通检查（使用真实 B 代码与数据，输出仅放临时目录）：
  python -m tasks.augmentation.runner --smoke --experiment all
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import math
import platform
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from .config import OWNER, build_baseline_config, build_experiment_config
from .transforms import (
    AUGMENTATION_SPECS,
    DEFAULT_IMAGE_SIZE,
    apply_augmentation_preview,
    build_train_transform,
    load_baseline_normalization,
)

TASK_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TASK_DIR.parents[1]  # plant_disease_cnn_assignment
LAB3_ROOT = PROJECT_ROOT.parent
DEFAULT_BASELINE_ROOT = PROJECT_ROOT
DEFAULT_DATA_ROOT = PROJECT_ROOT / "datasets" / "beans"
DEFAULT_EXPERIMENTS_ROOT = LAB3_ROOT / "experiments"
DEFAULT_CHECKPOINT_ROOT = LAB3_ROOT / ".local" / "checkpoints"
B_BASELINE_COMMIT = "c9daad9"  # origin/lab3-b-baseline，B 冻结基础包提交

SUMMARY_COLUMNS = [
    "experiment_id", "owner", "seed", "model", "augmentation", "batchnorm", "dropout",
    "scheduler", "sampler", "epochs", "selected_epoch", "val_accuracy", "test_accuracy",
    "macro_precision", "macro_recall", "macro_f1", "recall_angular_leaf_spot",
    "recall_bean_rust", "recall_healthy", "parameters", "training_seconds",
    "hardware", "git_commit", "artifact_path",
]

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


class BaselineNotReady(RuntimeError):
    """B 的冻结基础包或数据尚未就绪，不能产出有效正式结果。"""


def load_baseline(baseline_root: Path) -> Dict[str, Any]:
    """一次性加载 B 冻结基础包模块，不修改任何 B 文件。"""
    root = Path(baseline_root).resolve()
    if not (root / "train.py").is_file() or not (root / "data.py").is_file():
        raise BaselineNotReady(
            f"未在 {root} 找到 B 冻结基础包（train.py / data.py）；"
            "请先合并或提供 lab3-b-baseline 代码。"
        )
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    names = ["config", "data", "main", "models", "records", "test", "train", "transforms", "visualize"]
    mods = {name: importlib.import_module(name) for name in names}
    return mods


def git_commit_hash() -> str:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(LAB3_ROOT), stderr=subprocess.DEVNULL, text=True
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=str(LAB3_ROOT), stderr=subprocess.DEVNULL, text=True
        ).strip()
        return commit + ("-dirty" if status else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def hardware_description(b_modules: Dict[str, Any], device: torch.device) -> str:
    return str(b_modules["records"].hardware_name(device))


def resolve_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


def bind_a1_transform(b_modules: Dict[str, Any], mean: Sequence[float], std: Sequence[float]) -> None:
    """把 A1 训练变换绑定到 B 的 build_custom_transforms（仅当前进程生效）。"""
    b_transforms = b_modules["transforms"]

    def _custom(config):
        if config.image_size != DEFAULT_IMAGE_SIZE:
            raise ValueError("A1 要求 image_size=128")
        return build_train_transform("A1", config.image_size, mean, std)

    b_transforms.build_custom_transforms = _custom


def _copy_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save_checkpoint(
    b_modules: Dict[str, Any],
    model: torch.nn.Module,
    cfg: Any,
    experiment_id: str,
    seed: int,
    selected_epoch: int,
    val_loss: float,
    val_accuracy: float,
    class_to_idx: Dict[str, int],
    mean: Sequence[float],
    std: Sequence[float],
    checkpoint_dir: Path,
    output_dir: Path,
) -> Dict[str, Any]:
    records = b_modules["records"]
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = checkpoint_dir / f"{experiment_id}-seed-{seed}-epoch{selected_epoch:02d}-best.pt"
    payload = {
        "experiment_id": experiment_id,
        "owner": OWNER,
        "config": asdict(cfg),
        "augmentation_spec": AUGMENTATION_SPECS[experiment_id],
        "normalize_mean": list(mean),
        "normalize_std": list(std),
        "class_to_idx": dict(class_to_idx),
        "selected_epoch": selected_epoch,
        "val_loss": val_loss,
        "val_accuracy": val_accuracy,
        "model_state_dict": model.state_dict(),
    }
    torch.save(payload, ckpt_path)
    sha = records.sha256(ckpt_path)
    md = f"""# 检查点索引：{experiment_id} / seed-{seed}

- **构造方式**：B 冻结基础包 `SimpleCNN`（num_classes=3，输入 `[N,3,128,128]`，输出 `[N,3]` logits；交叉熵前不加 Softmax），从 B 冻结权重配置从头训练。
- **选中轮次**：第 {selected_epoch} 轮（最低验证 loss {val_loss:.6f}，验证 Accuracy {val_accuracy:.4f}）；已恢复该轮权重后评价。
- **本地文件**：`{ckpt_path.as_posix()}`（位于 Git 忽略的 `.local/` 目录，不提交二进制）。
- **SHA-256**：`{sha}`
- **可访问附件/链接**：`[待上传后填写]`
- **恢复方法**：`torch.load(path, map_location='cpu', weights_only=True)`，按 `config` 重建 `SimpleCNN`，加载 `model_state_dict`，类别映射 `{json.dumps(class_to_idx, ensure_ascii=False)}`，评估变换为 `Resize((128,128)) + ToTensor + Normalize(mean={list(mean)}, std={list(std)})`。

> 交付前请将该权重文件上传到小组可访问附件或网盘，并把链接替换为真实地址；不要在 Git 中提交大二进制。
"""
    (output_dir / "checkpoint.md").write_text(md, encoding="utf-8")
    return {"path": str(ckpt_path), "sha256": sha, "attachment_link": "[待上传后填写]"}


def make_augmentation_preview(
    output_dir: Path,
    experiment_id: str,
    seed: int,
    data_root: Path,
    mean: Sequence[float],
    std: Sequence[float],
    classes: Sequence[str],
    n_augmented: int = 3,
) -> Optional[str]:
    """每类取训练集第一张原始图，固定种子重复变换 3 次，核查病斑保留与边缘风险。"""
    train_root = data_root / "train"
    sample_images: List[Tuple[str, Image.Image]] = []
    for cname in classes:
        files = sorted(p for p in (train_root / cname).iterdir()
                       if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"))
        if files:
            with Image.open(files[0]) as im:
                sample_images.append((cname, im.convert("RGB")))
    if not sample_images:
        return None
    mean_t = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
    fig, axes = plt.subplots(
        len(sample_images), 1 + n_augmented,
        figsize=(2.2 * (1 + n_augmented), 2.25 * len(sample_images)), squeeze=False,
    )
    for r, (cname, im) in enumerate(sample_images):
        axes[r, 0].imshow(im.resize((128, 128)))
        axes[r, 0].set_title(f"{cname}\noriginal", fontsize=8.5)
        axes[r, 0].axis("off")
        _, aug_tensors = apply_augmentation_preview(
            [im], experiment_id, n_augmented=n_augmented, seed=seed,
            image_size=DEFAULT_IMAGE_SIZE, mean=mean, std=std,
        )
        for k in range(n_augmented):
            arr = aug_tensors[k].mul(std_t).add(mean_t).clamp(0, 1)
            axes[r, 1 + k].imshow(arr.permute(1, 2, 0).numpy())
            axes[r, 1 + k].set_title(f"{experiment_id} aug {k + 1}", fontsize=8.5)
            axes[r, 1 + k].axis("off")
    fig.suptitle(f"{experiment_id} (seed {seed}) 训练增强示例 / 病斑保留与边缘风险核查", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = output_dir / "figures" / "augmentation-preview.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return "figures/augmentation-preview.png"


def _load_existing_metrics(exp_id: str, experiments_root: Path) -> Optional[Dict[str, Any]]:
    candidates = [experiments_root / exp_id / "seed-42" / "metrics.json"]
    if exp_id == "E0":
        # 若 B 的 PR 尚未合入当前工作区，也可从本地冻结引用目录读取 E0 指标
        candidates.append(LAB3_ROOT / ".local" / "e0-reference" / "metrics.json")
    for path in candidates:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    return None


def write_analysis(
    output_dir: Path,
    experiment_id: str,
    config: Dict[str, Any],
    history: Sequence[Dict[str, Any]],
    fit_info: Dict[str, Any],
    metrics: Dict[str, Any],
    classes: Sequence[str],
    figures: Dict[str, Optional[str]],
    experiments_root: Path,
) -> None:
    seed = config["seed"]
    sel = fit_info["selected_epoch"]
    comp_id = "E0" if experiment_id == "E1" else "E1"
    comparison = _load_existing_metrics(comp_id, experiments_root)
    e0 = _load_existing_metrics("E0", experiments_root)

    def fmt(key: str) -> str:
        val = metrics[key]
        # B 的 metrics.json 用 precision/recall 表示宏平均，本组 summary 用 macro_precision/macro_recall
        comp_key = {"macro_precision": "precision", "macro_recall": "recall"}.get(key, key)
        if comparison is None or (comp_key not in comparison and key not in comparison):
            return f"{val:.4f}（{comp_id} 对照待就绪）"
        base = float(comparison.get(comp_key, comparison.get(key)))
        diff = val - base
        return f"{val:.4f}（{comp_id} {base:.4f}，{diff:+.4f}）"

    cm = metrics["confusion_matrix"]
    healthy_idx = classes.index("healthy") if "healthy" in classes else -1
    disease_to_healthy = sum(
        cm[i][healthy_idx] for i in range(len(classes)) if healthy_idx >= 0 and i != healthy_idx
    )
    cm_rows = "；".join(
        f"{classes[i]}: " + ", ".join(f"{cm[i][j]}" for j in range(len(classes)))
        for i in range(len(classes))
    )
    first, last = history[0], history[-1]
    spec = config["augmentation"]

    lines = [
        f"# {experiment_id} 实验分析（成员 A，seed {seed}）",
        "",
        "## 目标与对照",
        "",
        f"- **目标**：{'在固定 SimpleCNN 上验证框架参考增强的泛化效果（E1-E0）' if experiment_id == 'E1' else '在固定 SimpleCNN 上验证自拟病斑保留温和增强（A1-E1，自主组合一）'}。",
        f"- **对照**：{experiment_id} 与 {comp_id} 仅训练增强策略不同；网络结构、官方划分、128×128、batch 32、Adam、交叉熵、10 轮、lr 0.001、weight_decay 0、seed 42、最低验证 loss 选轮与确定性评估变换全部继承 B 冻结基础包（{B_BASELINE_COMMIT}）。",
        "",
        "## 变化因素与固定因素",
        "",
        f"- 训练增强：`{spec['name']}`（{spec['description']}）。{spec['lesion_preservation']}",
        f"- 算子：Resize({spec['resize']})；"
        + ("RandomResizedCrop(128, scale=0.8~1.0)；" if spec["random_resized_crop"] else "不随机裁剪；")
        + f"水平翻转 {spec['horizontal_flip']}；"
        + (f"旋转 ±{spec['rotation_degrees']}°（不扩边，constant 填充 fill=0，存在角区黑边风险）；" if spec["rotation_degrees"] else "不旋转；")
        + f"ColorJitter {json.dumps(spec['color_jitter'], ensure_ascii=False)}；不随机擦除。",
        f"- 归一化与评估：mean={config['normalization']['mean']}, std={config['normalization']['std']}；评估变换与 B 的 val_tf 完全一致。",
        f"- 参数量：{fit_info['parameters']:,}（SimpleCNN，与 E0 相同）；训练耗时：{fit_info['training_seconds']:.2f} s（完整 10 轮训练与逐轮验证，不含最终测试与绘图）。",
        "",
        "## 训练过程与结果",
        "",
        f"- 选中轮次：第 {sel} 轮，验证 loss {fit_info['selected_val_loss']:.6f}，验证 Accuracy {fit_info['selected_val_accuracy']:.4f}（{round(fit_info['selected_val_accuracy'] * 133)}/133）。",
        f"- 首轮 train/val loss {first['train_loss']:.4f}/{first['val_loss']:.4f}，末轮 {last['train_loss']:.4f}/{last['val_loss']:.4f}；首轮 train/val acc {first['train_accuracy']:.4f}/{first['val_accuracy']:.4f}，末轮 {last['train_accuracy']:.4f}/{last['val_accuracy']:.4f}。",
        f"- 测试集（128 张）Accuracy：{fmt('accuracy')}；Macro-Precision：{fmt('macro_precision')}；Macro-Recall：{fmt('macro_recall')}；Macro-F1：{fmt('macro_f1')}。",
        "- 逐类召回与 support：" + "；".join(
            f"{name} {metrics['per_class'][name]['recall']:.4f} ({metrics['per_class'][name]['support']})"
            for name in classes
        ),
        f"- 病害误判为健康（真实非 healthy、预测 healthy）：{disease_to_healthy} 张；原始混淆矩阵（行真实、列预测，顺序 {list(classes)}）：{cm_rows}。",
        "",
        "## 图表",
        "",
        f"- 训练曲线：{figures['history']}",
        f"- 混淆矩阵：{figures['confusion_matrix']}",
        f"- 正确样本：{figures['examples_correct']}",
        f"- 错误样本：{figures['examples_wrong'] or '本次测试集无错分，按规范不凑图'}",
        f"- 增强示例（病斑保留与边缘风险）：{figures['augmentation_preview']}",
        "",
        "## 讨论与局限",
        "",
        "- 单种子（42）观察，不宣称统计显著；增强是否带来泛化收益需同时看验证与测试以及逐类召回，不能只取测试最高点。",
        "- 与 B 的 E0 在不同机器/CPU 上完成，训练耗时不能直接作为算法速度倍数比较；模型结构相同，参数量可直接比较。",
        "- A1 与 E1 同时改变了缩放/裁剪、旋转与颜色扰动强度，属于整体策略对比，差异不能单独归因于某一个算子。",
        "- 病斑保留的定性依据来自 `augmentation-preview.png`；若 A1 仍出现病害漏判为健康，应结合 `examples-wrong.png` 中的具体叶片说明是否由旋转角区、亮度对比度或病斑形态导致。",
        (f"- E0 基线对照（B）：test Accuracy {e0['accuracy']:.4f}，Macro-F1 {e0['macro_f1']:.4f}；E0 中 bean_rust 召回最低（{e0['per_class']['bean_rust']['recall']:.4f}），可重点观察本组是否改善该类而不显著牺牲其他类。" if e0 else ""),
        "",
    ]
    (output_dir / "analysis.md").write_text("\n".join(lines), encoding="utf-8")


def run_experiment(
    experiment_id: str,
    baseline_root: Path,
    data_root: Path,
    output_dir: Path,
    checkpoint_root: Path,
    experiments_root: Path = DEFAULT_EXPERIMENTS_ROOT,
    device: str = "auto",
    epochs: Optional[int] = None,
    seed: Optional[int] = None,
    smoke: bool = False,
) -> Dict[str, Any]:
    if experiment_id not in AUGMENTATION_SPECS:
        raise ValueError(f"成员 A 只负责 E1/A1，收到 {experiment_id}")

    mean, std, _ = load_baseline_normalization(baseline_root)
    b = load_baseline(baseline_root)
    if experiment_id == "A1":
        bind_a1_transform(b, mean, std)

    data_dir_rel = str(Path(data_root).resolve().relative_to(Path(baseline_root).resolve()).as_posix())
    cfg = build_baseline_config(experiment_id, baseline_root, data_dir=data_dir_rel, epochs=epochs, seed=seed)
    device_obj = torch.device(resolve_device(device))
    device_obj = b["main"].setup_device_and_seed(
        b["config"].Config(**{**asdict(cfg), "device": str(device_obj)})
    )
    # 保持 cfg.device 与实际设备一致后再传给 fit / evaluate
    cfg.device = str(device_obj)

    data_train = b["data"].build_dataloaders(cfg, include_test=False)
    model = b["models"].build_model(cfg).to(device_obj)
    criterion = b["train"].build_criterion(cfg, data_train["train_class_counts"], device_obj)
    optimizer, scheduler = b["train"].build_optimizer_and_scheduler(model, cfg)

    fit_info = b["train"].fit(
        model, data_train["train_loader"], data_train["val_loader"],
        criterion, optimizer, scheduler, cfg, device_obj,
    )
    fit_info["selected_val_accuracy"] = fit_info["val_accuracy"]
    fit_info["selected_val_loss"] = fit_info["val_loss"]
    selected_epoch = int(fit_info["selected_epoch"])
    parameters = int(fit_info["parameters"])
    training_seconds = float(fit_info["training_seconds"])

    # 训练阶段不读测试集；选中权重确定后再构建含测试加载器的数据字典做最终评价。
    data_all = b["data"].build_dataloaders(cfg, include_test=True)
    classes = data_all["classes"]
    class_to_idx = data_all["class_to_idx"]
    val_scores = b["train"].evaluate(model, data_all["val_loader"], criterion, device_obj)
    val_rows = b["records"].prediction_rows(data_all["val_loader"], val_scores)
    metrics, test_rows = b["test"].evaluate_test(
        fit_info["model"], data_all["test_loader"], criterion, device_obj, classes
    )
    metrics.update(
        test_samples=len(data_all["test_loader"].dataset),
        selected_epoch=selected_epoch,
        baseline_commit=B_BASELINE_COMMIT,
    )
    # 同时保留 B 的 precision/recall 键与小组规范要求的 macro_* 别名
    metrics["macro_precision"] = metrics["precision"]
    metrics["macro_recall"] = metrics["recall"]

    output_dir.mkdir(parents=True, exist_ok=True)
    config_dict = build_experiment_config(
        experiment_id, baseline_root, data_root, output_dir, device=str(device_obj),
        epochs=cfg.epochs, seed=cfg.seed,
    )
    config_dict["status"] = "smoke" if smoke else "completed"
    b["records"].write_json(output_dir / "config.json", config_dict)
    b["records"].write_csv(output_dir / "history.csv", fit_info["history"])
    b["records"].write_csv(output_dir / "validation_predictions.csv", val_rows)
    b["records"].write_json(output_dir / "metrics.json", metrics)
    b["records"].write_csv(output_dir / "predictions.csv", test_rows)
    matrix_rows = [
        {"true_label": c, **dict(zip(classes, row))}
        for c, row in zip(classes, metrics["confusion_matrix"])
    ]
    b["records"].write_csv(output_dir / "confusion_matrix.csv", matrix_rows)

    ckpt = save_checkpoint(
        b, fit_info["model"], cfg, experiment_id, int(cfg.seed), selected_epoch,
        fit_info["val_loss"], fit_info["selected_val_accuracy"], class_to_idx,
        mean, std, checkpoint_root, output_dir,
    )

    figures_dir = output_dir / "figures"
    b["visualize"].plot_history(
        fit_info["history"], figures_dir / "history.png", experiment_id, cfg.seed
    )
    b["visualize"].plot_confusion_matrix(
        metrics["confusion_matrix"], classes, figures_dir / "confusion_matrix.png",
        experiment_id, cfg.seed,
    )
    b["visualize"].plot_prediction_examples(
        test_rows, classes, figures_dir / "examples-correct.png", correct=True,
        data_dir=data_root, experiment_id=experiment_id, seed=cfg.seed,
    )
    b["visualize"].plot_prediction_examples(
        test_rows, classes, figures_dir / "examples-wrong.png", correct=False,
        data_dir=data_root, experiment_id=experiment_id, seed=cfg.seed,
    )
    preview = make_augmentation_preview(output_dir, experiment_id, int(cfg.seed), data_root, mean, std, classes)
    figures = {
        "history": "figures/history.png",
        "confusion_matrix": "figures/confusion_matrix.png",
        "examples_correct": "figures/examples-correct.png",
        "examples_wrong": "figures/examples-wrong.png" if (figures_dir / "examples-wrong.png").is_file() else None,
        "augmentation_preview": preview,
    }

    summary_row = {
        "experiment_id": experiment_id,
        "owner": OWNER,
        "seed": cfg.seed,
        "model": "SimpleCNN",
        "augmentation": AUGMENTATION_SPECS[experiment_id]["name"],
        "batchnorm": False,
        "dropout": 0,
        "scheduler": "none",
        "sampler": "none",
        "epochs": cfg.epochs,
        "selected_epoch": selected_epoch,
        "val_accuracy": fit_info["selected_val_accuracy"],
        "test_accuracy": metrics["accuracy"],
        "macro_precision": metrics["precision"],
        "macro_recall": metrics["recall"],
        "macro_f1": metrics["macro_f1"],
        **{f"recall_{c}": metrics["per_class"][c]["recall"] for c in classes},
        "parameters": parameters,
        "training_seconds": round(training_seconds, 6),
        "hardware": hardware_description(b, device_obj),
        "git_commit": git_commit_hash(),
        "artifact_path": f"lab3/experiments/{experiment_id}/seed-{cfg.seed}/",
    }
    b["records"].write_csv(output_dir / "summary.csv", [summary_row])
    run_info = {
        "experiment_id": experiment_id,
        "owner": OWNER,
        "seed": cfg.seed,
        "status": "smoke" if smoke else "completed",
        "baseline_commit": B_BASELINE_COMMIT,
        "git_commit": summary_row["git_commit"],
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": b["records"].torchvision.__version__,
        },
        "device": str(device_obj),
        "hardware": summary_row["hardware"],
        "data_root": str(data_root),
        "class_to_idx": class_to_idx,
        "train_samples": len(data_train["train_loader"].dataset),
        "validation_samples": len(data_all["val_loader"].dataset),
        "test_samples": len(data_all["test_loader"].dataset),
        "selected_epoch": selected_epoch,
        "val_loss": fit_info["val_loss"],
        "val_accuracy": fit_info["selected_val_accuracy"],
        "parameters": parameters,
        "training_seconds": training_seconds,
        "timing": "全部训练轮次及逐轮验证，排除初始化、写盘、重载复核、测试和绘图；与 B 的口径一致",
        "selection": "最低 val_loss，并列取最早轮次（B train.fit）",
        "checkpoint": ckpt,
        "figures": figures,
    }
    b["records"].write_json(output_dir / "run.json", run_info)
    write_analysis(output_dir, experiment_id, config_dict, fit_info["history"],
                   {**fit_info, "parameters": parameters}, metrics, classes, figures, experiments_root)
    print(f"[{experiment_id}] selected_epoch={selected_epoch}, val_acc={fit_info['selected_val_accuracy']:.4f}, "
          f"test_acc={metrics['accuracy']:.4f}, macro_f1={metrics['macro_f1']:.4f}, "
          f"params={parameters:,}, seconds={training_seconds:.2f}", flush=True)
    print(f"[{experiment_id}] 材料目录：{output_dir}", flush=True)
    return summary_row


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="成员 A：E1/A1 数据增强实验（复用 B 冻结基础包）")
    parser.add_argument("--experiment", choices=["E1", "A1", "all"], default="all")
    parser.add_argument("--baseline-root", type=Path, default=DEFAULT_BASELINE_ROOT)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--experiments-root", type=Path, default=DEFAULT_EXPERIMENTS_ROOT)
    parser.add_argument("--checkpoint-root", type=Path, default=DEFAULT_CHECKPOINT_ROOT)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=None, help="仅用于烟雾自检，正式运行不得覆盖冻结的 10 轮")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--smoke", action="store_true", help="输出仅放临时目录，不写正式实验目录")
    args = parser.parse_args(argv)

    ids = ["E1", "A1"] if args.experiment == "all" else [args.experiment]
    smoke_root = Path(tempfile.mkdtemp(prefix="lab3-a-smoke-")) if args.smoke else None
    try:
        for exp_id in ids:
            out = (smoke_root / exp_id / "seed-42") if args.smoke else (args.experiments_root / exp_id / "seed-42")
            ckpt = (smoke_root / "checkpoints") if args.smoke else args.checkpoint_root
            run_experiment(
                exp_id, baseline_root=args.baseline_root, data_root=args.data_root,
                output_dir=out, checkpoint_root=ckpt,
                experiments_root=smoke_root / "experiments" if args.smoke else args.experiments_root,
                device=args.device, epochs=args.epochs, seed=args.seed, smoke=args.smoke,
            )
    except (BaselineNotReady, FileNotFoundError) as exc:
        print(f"[成员 A] 前置条件未满足，未生成或覆盖正式结果：{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
