"""基础与参考增强变换。E0 使用确定性预处理，增强仅用于训练。"""
from torchvision import transforms

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

train_tf = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD)
])

train_tf_aug = transforms.Compose([
    transforms.Resize((144, 144)),
    transforms.RandomResizedCrop(128, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD)
])

val_tf = train_tf  # 基线训练与评估的缩放、张量转换和标准化完全一致。


def build_transforms(config):
    """根据 augmentation 选择训练变换，返回 (train_transform, eval_transform)。
    验证和测试共用确定性变换。使用自拟策略时再调用 build_custom_transforms。"""
    if config.image_size != 128:
        raise ValueError("当前框架的变换和 SimpleCNN 分类头要求 image_size=128")
    if not config.augmentation:
        return train_tf, val_tf
    if config.augmentation_strategy == "custom":
        return build_custom_transforms(config), val_tf
    if config.augmentation_strategy not in (None, "reference"):
        raise ValueError(f"未知增强策略 {config.augmentation_strategy}")
    return train_tf_aug, val_tf


def build_custom_transforms(config):
    """Task 2 自主优化或 Task 3 增强方向。自行设计组合及强度，返回训练变换。"""
    raise NotImplementedError("TODO build_custom_transforms")
