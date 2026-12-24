"""成员 A 的实验配置：继承 B 冻结的 Config，只切换训练增强策略。

E1 = Config(augmentation=True, augmentation_strategy="reference")
A1 = Config(augmentation=True, augmentation_strategy="custom") + 本地 A1 变换绑定
网络、划分、batch、优化器、轮数、学习率、选轮口径和评估变换全部沿用 B 的冻结设置。
"""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Optional

from .transforms import (
    DEFAULT_IMAGE_SIZE,
    DEFAULT_MEAN,
    DEFAULT_STD,
    describe_transforms,
    load_baseline_normalization,
)

OWNER = "A"
DEFAULT_BASELINE_ROOT = Path(__file__).resolve().parents[2]


def load_baseline_config_class(baseline_root: Path):
    """加载 B 冻结 config.py 中的 Config 类。"""
    path = Path(baseline_root) / "config.py"
    if not path.is_file():
        raise FileNotFoundError(f"未找到 B 冻结基础包 config.py：{path}")
    spec = importlib.util.spec_from_file_location("_lab3_baseline_config", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载 {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    if not hasattr(module, "Config"):
        raise AttributeError(f"{path} 中没有 Config 类")
    return module.Config


def build_baseline_config(
    experiment_id: str,
    baseline_root: Path = DEFAULT_BASELINE_ROOT,
    data_dir: str = "datasets/beans",
    epochs: Optional[int] = None,
    seed: Optional[int] = None,
):
    """构造传给 B 的函数使用的 Config 实例；只改变 augmentation 字段。"""
    if experiment_id not in ("E1", "A1"):
        raise ValueError(f"成员 A 只负责 E1/A1，收到 {experiment_id}")
    Config = load_baseline_config_class(baseline_root)
    cfg = Config(
        data_dir=data_dir,
        augmentation=True,
        augmentation_strategy="reference" if experiment_id == "E1" else "custom",
    )
    if epochs is not None:
        cfg.epochs = epochs
    if seed is not None:
        cfg.seed = seed
    return cfg


def build_experiment_config(
    experiment_id: str,
    baseline_root: Path = DEFAULT_BASELINE_ROOT,
    data_root: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    device: str = "auto",
    num_workers: int = 0,
    epochs: Optional[int] = None,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """构造实际生效配置，保证与 B 的 E0 冻结配置逐项一致（除训练变换）。"""
    cfg = build_baseline_config(experiment_id, baseline_root, epochs=epochs, seed=seed)
    mean, std, norm_source = load_baseline_normalization(baseline_root)
    if data_root is None:
        data_root = Path(baseline_root) / cfg.data_dir
    image_size = int(cfg.image_size)
    return {
        "experiment_id": experiment_id,
        "owner": OWNER,
        "seed": cfg.seed,
        "baseline_config": asdict(cfg),
        "baseline_config_source": f"baseline-config.py:{Path(baseline_root).name}",
        "normalization": {"mean": list(mean), "std": list(std), "source": norm_source},
        "augmentation": describe_transforms(experiment_id),
        "eval_transform": {
            "resize": [image_size, image_size],
            "to_tensor": True,
            "normalize": {"mean": list(mean), "std": list(std)},
            "deterministic": True,
            "same_as_baseline": True,
        },
        "optimization": {
            "criterion": "CrossEntropyLoss",
            "optimizer": cfg.optimizer_name,
            "learning_rate": cfg.learning_rate,
            "weight_decay": cfg.weight_decay,
            "epochs": cfg.epochs,
            "batch_size": cfg.batch_size,
            "selection": "lowest val_loss, tie -> earlier epoch (B train.fit)",
            "early_stopping": False,
            "scheduler": "none",
            "sampler": "none",
        },
        "runtime": {
            "device": device,
            "num_workers": num_workers,
            "baseline_root": str(Path(baseline_root).resolve()),
            "data_root": str(Path(data_root).resolve()),
            "output_dir": str(output_dir) if output_dir else None,
        },
    }
