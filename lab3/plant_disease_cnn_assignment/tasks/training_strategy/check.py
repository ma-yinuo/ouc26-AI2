"""检查 T1/S1 配置与 E2 结构一致性。"""
from tasks.model_ablation.configs import experiment_config as e2_config
from tasks.training_strategy.configs import ORDER, experiment_config
from models import build_model


def main():
    e2 = build_model(e2_config("E2"))
    e2_params = sum(p.numel() for p in e2.parameters())
    print(f"E2 参数={e2_params}")

    for exp_id in ORDER:
        cfg = experiment_config(exp_id)
        model = build_model(cfg)
        params = sum(p.numel() for p in model.parameters())
        out = model(torch.randn(2, 3, cfg.image_size, cfg.image_size)).shape
        print(
            f"{exp_id}: BN={cfg.use_batchnorm} Dropout={cfg.dropout} "
            f"参数={params} 输出={list(out)}"
        )
        assert params == e2_params, f"{exp_id} 参数量与 E2 不一致"
        assert list(out) == [2, cfg.num_classes], f"{exp_id} 输出形状异常"
    print("PASS: T1/S1 仅改变调度/采样，模型结构与 E2 一致")


if __name__ == "__main__":
    import torch

    main()