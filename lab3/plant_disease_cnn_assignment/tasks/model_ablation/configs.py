"""Task 2 网络改进与四格消融的固定配置。"""
from config import Config

# 四格只切换 BatchNorm 与分类头 Dropout；通道、卷积、池化、分类头和训练设置相同。
EXPERIMENTS = {
    "E2": {"use_batchnorm": True, "dropout": 0.3},
    "C00": {"use_batchnorm": False, "dropout": 0.0},
    "C10": {"use_batchnorm": True, "dropout": 0.0},
    "C01": {"use_batchnorm": False, "dropout": 0.3},
}
ORDER = ("E2", "C00", "C10", "C01")
OWNER = "C"


def experiment_config(experiment_id):
    """返回指定实验的完整生效配置；未知编号直接报错。"""
    if experiment_id not in EXPERIMENTS:
        raise ValueError(f"未知实验编号 {experiment_id}，可选 {', '.join(ORDER)}")
    switches = EXPERIMENTS[experiment_id]
    return Config(
        data_dir="datasets/beans",
        image_size=128,
        batch_size=32,
        num_classes=3,
        model_name="improved",
        # E2 与四格均使用 E1 的框架参考增强作为统一训练增强。
        augmentation=True,
        augmentation_strategy="reference",
        epochs=10,
        learning_rate=0.001,
        optimizer_name="Adam",
        seed=42,
        # 与 B 的 E0、A 的 E1 一致，固定在 CPU 上训练和计时。
        device="cpu",
        use_batchnorm=switches["use_batchnorm"],
        dropout=switches["dropout"],
        scheduler_name=None,
        early_stopping_patience=None,
        weight_decay=0.0,
        use_class_weights=False,
        sampler_strategy=None,
    )
