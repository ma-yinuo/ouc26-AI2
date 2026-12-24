"""Beans 数据加载。正式实验使用 build_dataloaders。"""
from collections import Counter
from pathlib import Path

import torch
from torchvision import datasets
from torch.utils.data import DataLoader

from transforms import build_transforms, train_tf


def reference_loaders():
    """【文档参考代码】仅将路径调整到本项目datasets/beans下。
    不在模块导入时执行；此示例不承担最终配置化和数据检查。
    """
    train_dataset = datasets.ImageFolder('datasets/beans/train', transform=train_tf)
    val_dataset = datasets.ImageFolder('datasets/beans/val', transform=train_tf)
    test_dataset = datasets.ImageFolder('datasets/beans/test', transform=train_tf)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    print(train_dataset.classes)
    return train_loader, val_loader, test_loader


def build_dataloaders(config, *, include_test=True):
    """使用 build_transforms 和 ImageFolder，检查类别编号、样本数及首批形状。
    返回含 train_loader、val_loader、test_loader、classes、class_to_idx、
    train_class_counts 的字典。仅打乱训练集。若自定义 sampler，关闭 shuffle。
    类别频数按训练集的类别编号排列。"""
    if config.batch_size <= 0:
        raise ValueError("batch_size 必须大于 0")
    root = Path(__file__).resolve().parent / config.data_dir
    train_transform, eval_transform = build_transforms(config)
    train = datasets.ImageFolder(root / "train", transform=train_transform)
    val = datasets.ImageFolder(root / "val", transform=eval_transform)
    splits = {"train": train, "val": val}
    if include_test:  # 正式训练时可以完全跳过测试集。
        splits["test"] = datasets.ImageFolder(root / "test", transform=eval_transform)

    if set(train.classes) != {"angular_leaf_spot", "bean_rust", "healthy"}:
        raise ValueError(f"训练集类别不符合 Beans 定义 {train.classes}")
    if len(train.classes) != config.num_classes:
        raise ValueError("num_classes 与数据集类别数不一致")
    for split, dataset in splits.items():
        if dataset.class_to_idx != train.class_to_idx:
            raise ValueError(f"{split} 类别编号与训练集不一致 {dataset.class_to_idx}")
        # 独立、顺序读取一个批次，避免预检提前消耗正式训练的随机顺序。
        probe = DataLoader(dataset, batch_size=config.batch_size, generator=torch.Generator())
        with torch.random.fork_rng(devices=[]):
            images, labels = next(iter(probe))
        n = min(config.batch_size, len(dataset))
        if images.shape != (n, 3, config.image_size, config.image_size) or labels.shape != (n,):
            raise ValueError(f"{split} 首批形状异常 {images.shape}, {labels.shape}")

    counts = Counter(train.targets)
    generator = None
    if config.seed is not None:
        generator = torch.Generator().manual_seed(config.seed)
    sampler = build_custom_sampler(train, config) if config.sampler_strategy else None
    # 仅训练集随机排列。保留最后不足一批的样本，确保每张图都参与统计。
    train_loader = DataLoader(
        train, batch_size=config.batch_size, shuffle=sampler is None,
        sampler=sampler, generator=generator, drop_last=False,
    )
    return {
        "train_loader": train_loader,
        "val_loader": DataLoader(val, batch_size=config.batch_size, shuffle=False),
        "test_loader": (DataLoader(splits["test"], batch_size=config.batch_size, shuffle=False)
                        if include_test else None),
        "classes": train.classes,
        "class_to_idx": train.class_to_idx,
        "train_class_counts": [counts[i] for i in range(config.num_classes)],
    }


def build_custom_sampler(train_dataset, config):
    """Task 3 采样方向。仅按所选方案实现，返回训练集采样器。"""
    raise NotImplementedError("TODO build_custom_sampler")
