"""E0 训练入口。运行 python main.py；只复核已训练权重可用 python main.py --verify。"""
import argparse
import json
import math
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from config import Config
from data import build_dataloaders
from models import build_model
from records import PROJECT, prediction_rows, run_directory, run_info, sha256, write_csv, write_json
from train import build_criterion, build_optimizer_and_scheduler, evaluate, fit
from transforms import MEAN, STD


def setup_device_and_seed(config):
    """固定权重初始化等随机过程，DataLoader 自己控制打乱顺序。"""
    device = torch.device(config.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if config.seed is not None:
        random.seed(config.seed)
        np.random.seed(config.seed)
        torch.manual_seed(config.seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    if device.type == "cpu":
        torch.set_num_threads(min(8, torch.get_num_threads()))
    return device


def load_checkpoint(path, device):
    """从保存的超参数重建网络，返回模型及检查点元数据。"""
    state = torch.load(path, map_location=device, weights_only=True)
    model = build_model(Config(**state["config"])).to(device)
    model.load_state_dict(state["model_state_dict"])
    return model.eval(), state


def verify_checkpoint(path, device, data):
    """重新读盘，在验证集上复算损失和准确率，不使用测试集选模型。"""
    model, state = load_checkpoint(path, device)
    if state["class_to_idx"] != data["class_to_idx"]:
        raise ValueError("检查点的类别编号与当前数据不一致")
    criterion = build_criterion(Config(**state["config"]), data["train_class_counts"], device)
    val = evaluate(model, data["val_loader"], criterion, device)
    if (not math.isclose(val["loss"], state["val_loss"], rel_tol=1e-5, abs_tol=1e-7)
            or val["accuracy"] != state["val_accuracy"]):
        raise ValueError("重载模型后的验证结果与选中轮次不一致")
    print(f"重载验证通过，epoch={state['selected_epoch']}，"
          f"loss={val['loss']:.6f}，accuracy={val['accuracy']:.2%}")
    return val


def run_experiment(config):
    """训练 E0 并保存可供第五部分独立重载的最佳权重。"""
    if config.model_name != "simple" or config.augmentation or config.sampler_strategy:
        raise ValueError("E0 使用 SimpleCNN，无数据增强和自定义采样")
    device = setup_device_and_seed(config)
    data = build_dataloaders(config, include_test=False)
    model = build_model(config).to(device)
    criterion = build_criterion(config, data["train_class_counts"], device)
    optimizer, scheduler = build_optimizer_and_scheduler(model, config)
    folder = run_directory(config)
    info = run_info(config, device, data)
    print(f"E0  {info['hardware']}  {device}  {folder}", flush=True)
    write_json(folder / "config.json", {
        **asdict(config), "device": str(device), "criterion": "CrossEntropyLoss",
        "normalize_mean": MEAN, "normalize_std": STD,
    })
    write_json(folder / "run.json", info)
    try:
        result = fit(model, data["train_loader"], data["val_loader"], criterion,
                     optimizer, scheduler, config, device)
        write_csv(folder / "history.csv", result["history"])
        best = {k: result[k] for k in ("selected_epoch", "val_loss", "val_accuracy")}
        path = folder / "best.pt"
        torch.save({
            **best, "config": asdict(config), "class_to_idx": data["class_to_idx"],
            "model_state_dict": result["model"].state_dict(),
        }, path)
        val = verify_checkpoint(path, device, data)
        write_csv(folder / "validation_predictions.csv", prediction_rows(data["val_loader"], val))
        info.update(best, status="validation_verified", parameters=result["parameters"],
                    training_seconds=result["training_seconds"], checkpoint_sha256=sha256(path))
    except Exception as error:
        info.update(status="failed", error=str(error))
        raise
    finally:
        write_json(folder / "run.json", info)
    print(f"训练与逐轮验证用时 {info['training_seconds']:.2f} 秒，权重保存在 {path}")
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="E0 训练与验证")
    parser.add_argument("--verify", nargs="?", type=Path,
                        const=PROJECT / "outputs/E0/seed-42/best.pt",
                        help="只复核检查点，可指定 best.pt 路径")
    args = parser.parse_args()
    if args.verify:
        metadata = json.loads(args.verify.with_name("run.json").read_text(encoding="utf-8"))
        if sha256(args.verify) != metadata["checkpoint_sha256"]:
            raise ValueError("检查点 SHA-256 与 run.json 不一致")
        config = Config(**torch.load(args.verify, map_location="cpu", weights_only=True)["config"])
        verify_checkpoint(args.verify, setup_device_and_seed(config), build_dataloaders(config, include_test=False))
    else:
        run_experiment(Config())
