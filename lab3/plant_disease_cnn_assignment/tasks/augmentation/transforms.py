"""成员 A 的增强变换：E1 参考增强与 A1 病斑保留温和增强。

严格对齐 B 冻结基础包（lab3-b-baseline）：
- 归一化沿用 B 的 transforms.MEAN / STD = (0.485, 0.456, 0.406) / (0.229, 0.224, 0.225)。
- E1 与 B 的 train_tf_aug 完全一致：Resize((144,144)) + RandomResizedCrop(128, 0.8~1.0)
  + RandomHorizontalFlip(0.5) + ColorJitter(0.2, 0.2, 0.2)；与 E0 仅训练变换不同。
- A1 自拟温和策略：Resize((128,128)) + RandomHorizontalFlip(0.5) + RandomRotation(±10°)
  + ColorJitter(brightness=0.1, contrast=0.1)；不随机裁剪、不擦除、不扰动饱和度。
- 验证/测试变换与 B 的 val_tf 完全一致：Resize((128,128)) + ToTensor + Normalize。

随机增强仅用于训练集；验证与测试确定性、固定顺序。
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Dict, Sequence, Tuple

from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode

DEFAULT_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
DEFAULT_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)
DEFAULT_IMAGE_SIZE = 128

E1_SPEC: Dict[str, object] = {
    "experiment_id": "E1",
    "owner": "A",
    "name": "reference",
    "description": "框架参考增强（与 B transforms.train_tf_aug 一致）",
    "resize": [144, 144],
    "random_resized_crop": {"size": 128, "scale": [0.8, 1.0]},
    "horizontal_flip": 0.5,
    "rotation_degrees": 0,
    "color_jitter": {"brightness": 0.2, "contrast": 0.2, "saturation": 0.2, "hue": 0.0},
    "random_erasing": False,
    "lesion_preservation": "随机裁剪可能去掉叶片边缘病斑；较强颜色扰动可能弱化病斑与健康组织的色差。",
}

A1_SPEC: Dict[str, object] = {
    "experiment_id": "A1",
    "owner": "A",
    "name": "custom_lesion_preserving",
    "description": "自拟温和增强（病斑保留，自主组合一）",
    "resize": [128, 128],
    "random_resized_crop": None,
    "horizontal_flip": 0.5,
    "rotation_degrees": 10,
    "rotation_fill": 0,
    "rotation_padding_mode": "constant",
    "color_jitter": {"brightness": 0.1, "contrast": 0.1, "saturation": 0.0, "hue": 0.0},
    "random_erasing": False,
    "lesion_preservation": "不做裁剪/擦除与饱和度扰动，仅用小幅几何与亮度对比度变化降低姿态/光照依赖；旋转不扩边，可能引入少量黑色角区，需在增强示例中核查该边缘风险。",
}

AUGMENTATION_SPECS: Dict[str, Dict[str, object]] = {"E1": E1_SPEC, "A1": A1_SPEC}


def load_baseline_normalization(baseline_root: Path) -> Tuple[Tuple[float, ...], Tuple[float, ...], str]:
    """从 B 冻结的 transforms.py 读取 MEAN/STD，保证与 E0 完全一致。"""
    path = Path(baseline_root) / "transforms.py"
    if not path.is_file():
        return DEFAULT_MEAN, DEFAULT_STD, "a-constants-baseline-unavailable"
    spec = importlib.util.spec_from_file_location("_lab3_baseline_transforms", path)
    if spec is None or spec.loader is None:
        return DEFAULT_MEAN, DEFAULT_STD, "a-constants-baseline-unavailable"
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    mean = tuple(float(x) for x in getattr(module, "MEAN", DEFAULT_MEAN))
    std = tuple(float(x) for x in getattr(module, "STD", DEFAULT_STD))
    return mean, std, f"baseline-transforms:{path.name}"


def build_eval_transform(
    image_size: int = DEFAULT_IMAGE_SIZE,
    mean: Sequence[float] = DEFAULT_MEAN,
    std: Sequence[float] = DEFAULT_STD,
) -> transforms.Compose:
    """与 B 的 val_tf 完全一致的确定性评估变换。"""
    if image_size != DEFAULT_IMAGE_SIZE:
        raise ValueError("SimpleCNN 分类头与 B 冻结设置要求 image_size=128")
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size), interpolation=InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize(mean=tuple(mean), std=tuple(std)),
        ]
    )


def build_train_transform(
    experiment_id: str,
    image_size: int = DEFAULT_IMAGE_SIZE,
    mean: Sequence[float] = DEFAULT_MEAN,
    std: Sequence[float] = DEFAULT_STD,
) -> transforms.Compose:
    """按实验编号构造训练变换，只接受 E1 与 A1。"""
    spec = AUGMENTATION_SPECS.get(experiment_id)
    if spec is None:
        raise KeyError(f"未知增强实验编号 {experiment_id}，可选：{list(AUGMENTATION_SPECS)}")
    if image_size != DEFAULT_IMAGE_SIZE:
        raise ValueError("实验矩阵固定输入 128×128，如需修订必须由 B 同步冻结所有对照。")

    mean_t, std_t = tuple(mean), tuple(std)
    ops: list = []

    if experiment_id == "E1":
        ops.append(transforms.Resize(tuple(spec["resize"]), interpolation=InterpolationMode.BILINEAR))  # type: ignore[arg-type]
        crop = spec["random_resized_crop"]
        ops.append(
            transforms.RandomResizedCrop(
                int(crop["size"]),  # type: ignore[arg-type]
                scale=tuple(crop["scale"]),  # type: ignore[arg-type]
                interpolation=InterpolationMode.BILINEAR,
            )
        )
    else:  # A1
        ops.append(transforms.Resize(tuple(spec["resize"]), interpolation=InterpolationMode.BILINEAR))  # type: ignore[arg-type]

    ops.append(transforms.RandomHorizontalFlip(p=float(spec["horizontal_flip"])))

    if experiment_id == "A1":
        ops.append(
            transforms.RandomRotation(
                degrees=int(spec["rotation_degrees"]),  # type: ignore[arg-type]
                interpolation=InterpolationMode.BILINEAR,
                expand=False,
                fill=int(spec["rotation_fill"]),  # type: ignore[arg-type]
            )
        )

    cj = spec["color_jitter"]
    ops.append(
        transforms.ColorJitter(
            brightness=float(cj["brightness"]),  # type: ignore[union-attr]
            contrast=float(cj["contrast"]),  # type: ignore[union-attr]
            saturation=float(cj["saturation"]),  # type: ignore[union-attr]
            hue=float(cj["hue"]),  # type: ignore[union-attr]
        )
    )
    ops.extend([transforms.ToTensor(), transforms.Normalize(mean=mean_t, std=std_t)])
    return transforms.Compose(ops)


def build_custom_transforms(config, mean=DEFAULT_MEAN, std=DEFAULT_STD):
    """B 的 transforms.build_custom_transforms 兼容签名，返回 A1 训练变换。"""
    if config.image_size != DEFAULT_IMAGE_SIZE:
        raise ValueError("A1 要求 image_size=128")
    return build_train_transform("A1", config.image_size, mean, std)


def describe_transforms(experiment_id: str) -> Dict[str, object]:
    """返回便于写入 config.json 的变换规格（可序列化）。"""
    spec = AUGMENTATION_SPECS.get(experiment_id)
    if spec is None:
        raise KeyError(f"未知增强实验编号 {experiment_id}")
    return dict(spec)


def apply_augmentation_preview(
    images: Sequence[Image.Image],
    experiment_id: str,
    n_augmented: int = 3,
    seed: int = 42,
    image_size: int = DEFAULT_IMAGE_SIZE,
    mean: Sequence[float] = DEFAULT_MEAN,
    std: Sequence[float] = DEFAULT_STD,
) -> Tuple[list, list]:
    """对若干原始样本重复应用训练变换，返回 (原始图列表, 增强后张量列表)。

    仅用于可视化核查病斑保留与边缘风险，不参与训练或指标计算。
    """
    import random

    import torch

    train_tf = build_train_transform(experiment_id, image_size, mean, std)
    torch.manual_seed(seed)
    random.seed(seed)
    originals = [im.convert("RGB").resize((image_size, image_size)) for im in images]
    augmented = [train_tf(im) for im in originals for _ in range(n_augmented)]
    return originals, augmented
