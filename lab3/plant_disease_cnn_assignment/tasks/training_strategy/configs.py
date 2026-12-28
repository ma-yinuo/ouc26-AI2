"""D：训练调度 T1 与采样 S1 配置。"""
from config import Config

EXPERIMENTS = {
    "T1": {"scheduler_name": "reduce_lr", "early_stopping_patience": 4},
    "S1": {"scheduler_name": None, "sampler_strategy": "weighted"},
}
ORDER = ("T1", "S1")
OWNER = "D"


def experiment_config(experiment_id):
    if experiment_id not in EXPERIMENTS:
        raise ValueError(f"未知实验 {experiment_id}，可选: {', '.join(ORDER)}")
    switches = EXPERIMENTS[experiment_id]
    return Config(
        data_dir="datasets/beans",
        image_size=128,
        batch_size=32,
        num_classes=3,
        model_name="improved",
        augmentation=True,
        augmentation_strategy="reference",
        epochs=10,
        learning_rate=0.001,
        optimizer_name="Adam",
        seed=42,
        use_batchnorm=True,
        dropout=0.3,
        scheduler_name=switches.get("scheduler_name"),
        early_stopping_patience=switches.get("early_stopping_patience"),
        sampler_strategy=switches.get("sampler_strategy"),
    )