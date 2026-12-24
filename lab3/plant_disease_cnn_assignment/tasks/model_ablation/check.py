"""不训练、不读取数据的结构检查：验证四格开关确实只改 BN 与 Dropout。"""
from dataclasses import asdict

import torch
from torch import nn

from .configs import ORDER, experiment_config
from .run import build_experiment_model

EXPECTED = {
    "E2": {"batchnorm_modules": 3, "dropout_modules": 1, "parameters": 94083},
    "C00": {"batchnorm_modules": 0, "dropout_modules": 0, "parameters": 93635},
    "C10": {"batchnorm_modules": 3, "dropout_modules": 0, "parameters": 94083},
    "C01": {"batchnorm_modules": 0, "dropout_modules": 1, "parameters": 93635},
}


def main():
    configs = {experiment_id: experiment_config(experiment_id) for experiment_id in ORDER}
    fixed = asdict(configs["E2"])
    for field in ("use_batchnorm", "dropout"):
        fixed.pop(field)
    for experiment_id, config in configs.items():
        if {k: v for k, v in asdict(config).items() if k not in ("use_batchnorm", "dropout")} != fixed:
            raise ValueError(f"{experiment_id} 除 BN/Dropout 外的配置与 E2 不一致")

    generator = torch.Generator().manual_seed(0)
    images = torch.randn(2, 3, 128, 128, generator=generator)
    for experiment_id in ORDER:
        config = configs[experiment_id]
        model = build_experiment_model(config)
        batchnorm = sum(isinstance(m, nn.BatchNorm2d) for m in model.modules())
        dropout = [m for m in model.modules() if isinstance(m, nn.Dropout)]
        parameters = sum(p.numel() for p in model.parameters())
        expected = EXPECTED[experiment_id]
        assert batchnorm == expected["batchnorm_modules"], (experiment_id, batchnorm)
        assert len(dropout) == expected["dropout_modules"], (experiment_id, len(dropout))
        assert parameters == expected["parameters"], (experiment_id, parameters)
        if dropout:
            assert dropout[0].p == config.dropout
        for conv in (m for m in model.modules() if isinstance(m, nn.Conv2d)):
            assert conv.bias is not None, "卷积 bias 设置应保持一致"
        model.eval()
        with torch.inference_mode():
            logits = model(images)
        assert logits.shape == (2, 3) and torch.isfinite(logits).all()
        restored = build_experiment_model(config)
        restored.load_state_dict(model.state_dict())
        print(f"{experiment_id}: BN={batchnorm} Dropout={config.dropout} "
              f"参数={parameters:,} 输出={list(logits.shape)} OK")

    print("PASS: 四格只改变 BatchNorm 和 Dropout，结构与参数量符合预期")


if __name__ == "__main__":
    main()
