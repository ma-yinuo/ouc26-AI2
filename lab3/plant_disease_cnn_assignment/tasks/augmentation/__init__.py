"""成员 A：Task 2 数据增强 E1 与 Task 3 病斑保留增强 A1。"""

from .config import OWNER, build_experiment_config
from .transforms import (
    A1_SPEC,
    AUGMENTATION_SPECS,
    E1_SPEC,
    build_eval_transform,
    build_train_transform,
    describe_transforms,
)

__all__ = [
    "OWNER",
    "A1_SPEC",
    "E1_SPEC",
    "AUGMENTATION_SPECS",
    "build_experiment_config",
    "build_eval_transform",
    "build_train_transform",
    "describe_transforms",
]
