"""E0 基线默认配置。其他实验可在自己的入口覆盖相应字段。"""
from dataclasses import dataclass
from typing import Optional


@dataclass
class Config:
    data_dir: str = "datasets/beans"
    output_dir: str = "outputs"
    image_size: int = 128
    batch_size: int = 32
    num_classes: int = 3
    model_name: str = "simple"  # simple / improved / optimized
    augmentation: bool = False
    epochs: int = 10
    learning_rate: float = 0.001
    optimizer_name: str = "Adam"
    seed: Optional[int] = 42
    device: Optional[str] = None  # None 表示自动选择

    # 以下设置按所选方案使用，None 表示沿用参考行为或关闭该功能。
    augmentation_strategy: Optional[str] = None
    use_batchnorm: Optional[bool] = None
    dropout: Optional[float] = None
    scheduler_name: Optional[str] = None
    early_stopping_patience: Optional[int] = None
    weight_decay: float = 0.0
    use_class_weights: bool = False
    sampler_strategy: Optional[str] = None
