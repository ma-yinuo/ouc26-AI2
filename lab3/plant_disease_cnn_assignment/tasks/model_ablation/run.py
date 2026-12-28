"""C 的 Task 2 入口：训练并评价 ImprovedCNN 与四格 BN/Dropout 消融。

在工程目录运行：
    python -m tasks.model_ablation.run --experiment E2
    python -m tasks.model_ablation.run --experiment all

每个实验从头训练，按最低验证损失选权重，选定后再评价测试集。
"""
import argparse
import math
import platform
import subprocess
import zipfile
from dataclasses import asdict
from itertools import count
from pathlib import Path

import sklearn
import torch
import torchvision
from PIL import __version__ as pillow_version

from config import Config
from data import build_dataloaders
from main import setup_device_and_seed
from models.improved_cnn import ImprovedCNN
from records import PROJECT, hardware_name, prediction_rows, sha256, write_csv, write_json
from test import evaluate_test
from train import build_criterion, build_optimizer_and_scheduler, evaluate, fit
from transforms import MEAN, STD
from visualize import plot_confusion_matrix, plot_history, plot_prediction_examples

from .configs import ORDER, OWNER, experiment_config

REPO = PROJECT.parent.parent
EXPERIMENT_ROOT = PROJECT.parent / "experiments"
CHECKPOINT_ROOT = PROJECT / "outputs/model_ablation"
ZIP_ROOT = PROJECT.parent / ".local/checkpoints"
SOURCE_FILES = (
    "config.py",
    "data.py",
    "transforms.py",
    "train.py",
    "test.py",
    "records.py",
    "visualize.py",
    "main.py",
    "models/improved_cnn.py",
    "tasks/model_ablation/configs.py",
    "tasks/model_ablation/run.py",
)


def build_experiment_model(config):
    """按生效配置构造 ImprovedCNN，显式传入两个消融开关。"""
    return ImprovedCNN(
        num_classes=config.num_classes,
        use_batchnorm=bool(config.use_batchnorm),
        dropout=float(config.dropout),
    )


def load_experiment_checkpoint(path, device):
    """只依赖检查点内的配置和状态字典重建模型，供复核与交接。"""
    state = torch.load(path, map_location=device, weights_only=True)
    config = Config(**state["config"])
    model = build_experiment_model(config).to(device)
    model.load_state_dict(state["model_state_dict"])
    return model.eval(), state


def _git(*args, cwd):
    try:
        return subprocess.check_output(
            ["git", *args], cwd=cwd, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def archive_name(experiment_id, seed, epoch):
    return f"{experiment_id}-ImprovedCNN-seed{seed}-epoch{epoch:02d}.zip"


def reserve_run(experiment_id, seed):
    """以结果目录的独占创建分配编号，已有权重或附件也保留其编号。"""
    relative = Path(experiment_id) / f"seed-{seed}"
    for number in count(1):
        attempt = None if number == 1 else f"attempt-{number:02d}"
        suffix = Path(attempt or "")
        folder = EXPERIMENT_ROOT / relative / suffix
        weights = CHECKPOINT_ROOT / relative / suffix
        archives = ZIP_ROOT / suffix
        if weights.exists() or any(archives.glob(f"{experiment_id}-ImprovedCNN-seed{seed}-epoch*.zip")):
            continue
        try:
            folder.mkdir(parents=True)
        except FileExistsError:
            continue
        weights.mkdir(parents=True, exist_ok=True)
        return folder, weights, archives, attempt


def run_info(experiment_id, config, device, data, attempt):
    dirty = _git("status", "--porcelain", "--", ".", cwd=PROJECT)
    manifest = EXPERIMENT_ROOT / "E0/seed-42/data_manifest.csv"
    return {
        "experiment_id": experiment_id,
        "owner": OWNER,
        "seed": config.seed,
        "status": "training",
        "attempt": attempt,
        "git_commit": _git("rev-parse", "HEAD", cwd=REPO),
        "project_dirty": bool(dirty) if dirty is not None else None,
        "baseline_handoff_commit": _git(
            "log", "-1", "--format=%H", "--", "lab3/docs/baseline-handoff.md", cwd=REPO
        ),
        "source_sha256": {name: sha256(PROJECT / name) for name in SOURCE_FILES},
        "manifest_sha256": sha256(manifest) if manifest.exists() else None,
        "environment": {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "torchvision": torchvision.__version__,
            "numpy": __import__("numpy").__version__,
            "pillow": pillow_version,
            "sklearn": sklearn.__version__,
            "platform": platform.platform(),
        },
        "device": str(device),
        "hardware": hardware_name(device),
        "torch_threads": torch.get_num_threads(),
        "class_to_idx": data["class_to_idx"],
        "train_samples": len(data["train_loader"].dataset),
        "validation_samples": len(data["val_loader"].dataset),
        "timing": "全部训练轮次及逐轮验证，排除初始化、写盘、重载复核、测试和绘图",
        "selection": "最低 val_loss，并列取最早轮次",
        "model": {
            "name": "ImprovedCNN",
            "channels": [32, 64, 128],
            "batchnorm": bool(config.use_batchnorm),
            "dropout": float(config.dropout),
            "augmentation": "reference",
        },
    }


def config_payload(experiment_id, config, device):
    return {
        **asdict(config),
        "experiment_id": experiment_id,
        "owner": OWNER,
        "model": "ImprovedCNN",
        "device": str(device),
        "criterion": "CrossEntropyLoss",
        "normalize_mean": MEAN,
        "normalize_std": STD,
        "batchnorm": bool(config.use_batchnorm),
        "dropout": float(config.dropout),
        "augmentation_detail": (
            "Resize(144), RandomResizedCrop(128, scale=(0.8, 1.0)), "
            "RandomHorizontalFlip(0.5), ColorJitter(brightness=0.2, "
            "contrast=0.2, saturation=0.2); validation/test use Resize(128)"
        ),
    }


def inspect_layers(model, images):
    """登记每个叶子层的前向回调，记录形状与参数量，用于网络结构报告。"""
    rows = []
    handles = []
    names = {layer: name for name, layer in model.named_modules() if not list(layer.children())}

    def record(layer, inputs, output):
        rows.append({
            "name": names[layer],
            "type": type(layer).__name__,
            "input_shape": list(inputs[0].shape),
            "output_shape": list(output.shape),
            "parameters": sum(p.numel() for p in layer.parameters()),
        })

    try:
        for layer in names:
            handles.append(layer.register_forward_hook(record))
        logits = model(images)
    finally:
        for handle in handles:
            handle.remove()
    if not torch.isfinite(logits).all():
        raise ValueError("网络输出含非有限数")
    return rows


def make_checkpoint_doc(experiment_id, config, info, checkpoint, checkpoint_zip,
                        zip_sha, metrics):
    usage = f"""from tasks.model_ablation.run import load_experiment_checkpoint
import torch

model, state = load_experiment_checkpoint({checkpoint.name!r}, torch.device("cpu"))
classes = sorted(state["class_to_idx"], key=state["class_to_idx"].get)
"""
    return f"""# {experiment_id} 模型检查点 · ImprovedCNN · seed {config.seed}

本次运行的权重 ZIP 位于 `{checkpoint_zip.relative_to(REPO).as_posix()}`，包含 `{checkpoint.name}` 和训练记录 `run.json`。独立权重位于 `{checkpoint.relative_to(REPO).as_posix()}`。分发时随附对应运行的结果目录和此 ZIP。

| 文件 | 字节数 | SHA-256 |
| --- | ---: | --- |
| `{checkpoint_zip.name}` | {checkpoint_zip.stat().st_size:,} | `{zip_sha}` |
| `best.pt` | {checkpoint.stat().st_size:,} | `{info["checkpoint_sha256"]}` |

## 构造与恢复

配置为 BN {'开' if config.use_batchnorm else '关'}、Dropout={config.dropout}；三组卷积通道为 32、64、128，使用全局平均池化，分类头为 Dropout + 128→3。按如下方式重建并加载状态字典：

```python
from models.improved_cnn import ImprovedCNN
model = ImprovedCNN(num_classes=3, use_batchnorm={bool(config.use_batchnorm)}, dropout={float(config.dropout)})
```

存档包含 `config`、`model_state_dict`、`class_to_idx`、`selected_epoch`、`val_loss`、`val_accuracy`，不含优化器状态。`tasks.model_ablation.run.load_experiment_checkpoint` 会按存档配置重建模型并执行 `eval()`。类别编号为角斑病 0、豆锈病 1、健康 2，输入为 RGB 128×128，按框架均值和标准差标准化。

```python
{usage}```

## 选中结果

完整训练 10 轮后按最低验证损失选中第 {info["selected_epoch"]} 轮，验证交叉熵 {info["val_loss"]:.6f}，验证集判对 {round(info["val_accuracy"] * info["validation_samples"])}/{info["validation_samples"]}（{info["val_accuracy"]:.2%}）。相同权重在官方测试集判对 {round(metrics["accuracy"] * metrics["test_samples"])}/{metrics["test_samples"]}（{metrics["accuracy"]:.2%}），Macro-F1 为 {metrics["macro_f1"]:.2%}。训练时 Git 基准、文件摘要和环境见 [run.json](run.json) 与 [metrics.json](metrics.json)。
"""


def run_experiment(experiment_id):
    config = experiment_config(experiment_id)
    device = setup_device_and_seed(config)
    data = build_dataloaders(config, include_test=False)
    model = build_experiment_model(config).to(device)
    criterion = build_criterion(config, data["train_class_counts"], device)
    optimizer, scheduler = build_optimizer_and_scheduler(model, config)

    folder, checkpoint_folder, archive_folder, attempt = reserve_run(experiment_id, config.seed)
    info = run_info(experiment_id, config, device, data, attempt)
    write_json(folder / "config.json", config_payload(experiment_id, config, device))
    write_json(folder / "run.json", info)
    print(f"{experiment_id}  {info['hardware']}  {device}  {folder}", flush=True)
    try:
        result = fit(model, data["train_loader"], data["val_loader"], criterion,
                     optimizer, scheduler, config, device)
        write_csv(folder / "history.csv", result["history"])
        best = {key: result[key] for key in ("selected_epoch", "val_loss", "val_accuracy")}
        checkpoint = checkpoint_folder / "best.pt"
        torch.save({
            **best,
            "experiment_id": experiment_id,
            "owner": OWNER,
            "config": {**asdict(config), "device": str(device)},
            "class_to_idx": data["class_to_idx"],
            "model_state_dict": result["model"].state_dict(),
        }, checkpoint)

        # 独立重载选中权重，先核对验证集，再评价测试集。
        reloaded, state = load_experiment_checkpoint(checkpoint, device)
        if state["class_to_idx"] != data["class_to_idx"]:
            raise ValueError("检查点类别编号与数据不一致")
        val = evaluate(reloaded, data["val_loader"], criterion, device)
        if (not math.isclose(val["loss"], result["val_loss"], rel_tol=1e-5, abs_tol=1e-7)
                or val["accuracy"] != result["val_accuracy"]):
            raise ValueError("重载后的验证结果与选中轮次不一致")
        write_csv(folder / "validation_predictions.csv",
                  prediction_rows(data["val_loader"], val))

        images, _ = next(iter(data["val_loader"]))
        layers = inspect_layers(reloaded, images)
        if sum(row["parameters"] for row in layers) != result["parameters"]:
            raise ValueError("逐层参数量之和与总参数量不一致")
        write_csv(folder / "model_layers.csv", layers)

        test_loaders = build_dataloaders(config, include_test=True)
        metrics, predictions = evaluate_test(
            reloaded, test_loaders["test_loader"], criterion, device,
            test_loaders["classes"],
        )
        metrics.update(
            test_samples=len(test_loaders["test_loader"].dataset),
            selected_epoch=state["selected_epoch"],
            checkpoint_sha256=sha256(checkpoint),
            sklearn_version=sklearn.__version__,
            experiment_id=experiment_id,
        )
        write_json(folder / "metrics.json", metrics)
        write_csv(folder / "predictions.csv", predictions)
        matrix = [
            {"true_label": name, **dict(zip(test_loaders["classes"], row))}
            for name, row in zip(test_loaders["classes"], metrics["confusion_matrix"])
        ]
        write_csv(folder / "confusion_matrix.csv", matrix)

        info.update(
            status="validation_verified",
            selected_epoch=best["selected_epoch"],
            val_loss=best["val_loss"],
            val_accuracy=best["val_accuracy"],
            parameters=result["parameters"],
            training_seconds=result["training_seconds"],
            checkpoint_sha256=sha256(checkpoint),
        )
        write_json(folder / "run.json", info)

        # 测试方案已冻结，下面只做保存与展示，不再改变模型或阈值。
        figures = folder / "figures"
        figures.mkdir(parents=True, exist_ok=True)
        plot_history(result["history"], figures / "history.png",
                     experiment_id=experiment_id, seed=config.seed)
        plot_confusion_matrix(metrics["confusion_matrix"], metrics["class_names"],
                              figures / "confusion_matrix.png",
                              experiment_id=experiment_id, seed=config.seed)
        for correct, filename in ((True, "examples-correct.png"),
                                  (False, "examples-wrong.png")):
            plot_prediction_examples(
                predictions, metrics["class_names"], figures / filename,
                correct=correct, data_dir=PROJECT / config.data_dir,
                experiment_id=experiment_id, seed=config.seed,
            )

        summary = {
            "experiment_id": experiment_id, "owner": OWNER, "seed": config.seed,
            "model": "ImprovedCNN", "augmentation": "reference",
            "batchnorm": bool(config.use_batchnorm), "dropout": float(config.dropout),
            "scheduler": "none", "sampler": "none", "epochs": config.epochs,
            "selected_epoch": best["selected_epoch"],
            "val_accuracy": best["val_accuracy"], "test_accuracy": metrics["accuracy"],
            "macro_precision": metrics["precision"], "macro_recall": metrics["recall"],
            "macro_f1": metrics["macro_f1"],
            **{f"recall_{name}": metrics["per_class"][name]["recall"]
               for name in metrics["class_names"]},
            "parameters": result["parameters"],
            "training_seconds": result["training_seconds"],
            "hardware": info["hardware"], "git_commit": info["git_commit"],
            "artifact_path": folder.relative_to(REPO).as_posix() + "/",
        }
        write_csv(folder / "summary.csv", [summary])

        # 测试记录落盘后生成检查点说明和可分发压缩包。
        archive_folder.mkdir(parents=True, exist_ok=True)
        checkpoint_zip = archive_folder / archive_name(experiment_id, config.seed, best["selected_epoch"])
        info.update(status="test_completed", test_samples=metrics["test_samples"])
        write_json(folder / "run.json", info)
        with zipfile.ZipFile(checkpoint_zip, "x", zipfile.ZIP_DEFLATED) as archive:
            archive.write(checkpoint, "best.pt")
            archive.write(folder / "run.json", "run.json")
        (folder / "checkpoint.md").write_text(
            make_checkpoint_doc(experiment_id, config, info, checkpoint,
                                checkpoint_zip, sha256(checkpoint_zip), metrics),
            encoding="utf-8",
        )
        print(f"{experiment_id} 完成：test accuracy {metrics['accuracy']:.2%}，"
              f"Macro-F1 {metrics['macro_f1']:.2%}，权重 {checkpoint}", flush=True)
        return info
    except Exception as error:
        info.update(status="failed", error=str(error))
        write_json(folder / "run.json", info)
        raise


def main():
    parser = argparse.ArgumentParser(description="C：ImprovedCNN 与四格消融实验")
    parser.add_argument("--experiment", choices=(*ORDER, "all"), default="all")
    args = parser.parse_args()
    selected = ORDER if args.experiment == "all" else (args.experiment,)
    for experiment_id in selected:
        run_experiment(experiment_id)


if __name__ == "__main__":
    main()
