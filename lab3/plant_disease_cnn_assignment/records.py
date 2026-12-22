"""E0 的运行记录与模型存档。原始图片和权重仅保留在本地。"""
import csv
import hashlib
import json
import platform
import subprocess
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import __version__ as pillow_version

PROJECT = Path(__file__).resolve().parent


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run_directory(config):
    """重跑放到新的 attempt 目录，避免覆盖首次训练的结果。"""
    base = PROJECT / config.output_dir / "E0" / f"seed-{config.seed}"
    path = base
    attempt = 1
    while path.exists():
        attempt += 1
        path = base / f"attempt-{attempt:02}"
    path.mkdir(parents=True)
    return path


def hardware_name(device):
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    if platform.system() == "Windows":
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def run_info(config, device, data):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=PROJECT, text=True).strip()

    try:
        commit = git("rev-parse", "HEAD")
        dirty = bool(git("status", "--porcelain", "--", "."))
    except (OSError, subprocess.CalledProcessError):
        commit = dirty = None
    files = ["config.py", "data.py", "transforms.py", "models/__init__.py",
             "models/simple_cnn.py", "main.py", "train.py", "records.py"]
    manifest = PROJECT.parent / "experiments/E0/seed-42/data_manifest.csv"
    return {
        "experiment_id": "E0", "owner": "B", "seed": config.seed, "status": "training",
        "git_commit": commit, "project_dirty": dirty,
        "source_sha256": {name: sha256(PROJECT / name) for name in files},
        "manifest_sha256": sha256(manifest) if manifest.exists() else None,
        "environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                        "torchvision": torchvision.__version__, "numpy": np.__version__,
                        "pillow": pillow_version, "platform": platform.platform()},
        "device": str(device), "hardware": hardware_name(device),
        "torch_threads": torch.get_num_threads(), "class_to_idx": data["class_to_idx"],
        "train_samples": len(data["train_loader"].dataset),
        "validation_samples": len(data["val_loader"].dataset),
        "timing": "全部训练轮次及逐轮验证，排除初始化、写盘、重载复核、测试和绘图",
        "selection": "最低 val_loss，并列取最早轮次",
    }


def prediction_rows(loader, evaluation):
    """按确定性加载器的样本顺序记录相对路径和所有类别的概率。"""
    dataset = loader.dataset
    if not isinstance(loader.sampler, torch.utils.data.SequentialSampler):
        raise ValueError("保存逐图预测必须使用顺序加载器")
    if dataset.targets != evaluation["y_true"]:
        raise ValueError("预测标签顺序与样本清单不一致")
    root = Path(dataset.root).parent
    rows = []
    for i, (name, label) in enumerate(dataset.samples):
        probs = evaluation["y_prob"][i]
        pred = evaluation["y_pred"][i]
        rows.append({
            "path": Path(name).relative_to(root).as_posix(), "true_label": label,
            "pred_label": pred, "confidence": probs[pred],
            **{f"prob_{c}": probs[j] for j, c in enumerate(dataset.classes)},
        })
    return rows
