"""运行 python check_model.py，核对 E0 数据和网络。仅前向传播，不训练或评分。"""
import csv
from pathlib import Path

import torch

from config import Config
from data import build_dataloaders
from models import build_model

PROJECT = Path(__file__).resolve().parent


def check_batches(loader, config, split):
    """遍历整个划分，保留训练首批和尾批，用于检查不同批大小的前向传播。"""
    first = None
    count = 0
    for images, labels in loader:
        n = len(labels)
        if images.shape != (n, 3, config.image_size, config.image_size) or labels.shape != (n,):
            raise ValueError(f"{split} 批次形状异常")
        if images.dtype != torch.float32 or labels.dtype != torch.long:
            raise TypeError(f"{split} 图像应为 float32，标签应为 int64")
        if not torch.isfinite(images).all() or labels.min() < 0 or labels.max() >= config.num_classes:
            raise ValueError(f"{split} 图像含非有限值或标签越界")
        if first is None:
            first = images
        count += n
    if count != len(loader.dataset):
        raise ValueError(f"{split} 加载数量与数据集不符")
    print(f"{split}: {count} 张，{len(loader)} 批，首批 {list(first.shape)}，尾批 {len(images)} 张")
    return first, images


def inspect_model(model, images):
    """为每个实际执行的子层登记回调，记录一次完整 forward 的输入、输出和参数。"""
    rows = []
    handles = []

    def record(layer, inputs, output):
        params = sum(p.numel() for p in layer.parameters())
        rows.append((names[layer], type(layer).__name__, list(inputs[0].shape), list(output.shape), params))

    names = {layer: name for name, layer in model.named_modules() if not list(layer.children())}
    try:
        for layer in names:
            handles.append(layer.register_forward_hook(record))
        logits = model(images)
    finally:
        for handle in handles:
            handle.remove()
    return logits, rows


@torch.inference_mode()
def main():
    config = Config()
    torch.manual_seed(config.seed)
    data = build_dataloaders(config)
    print(data["class_to_idx"], data["train_class_counts"])
    first, last = check_batches(data["train_loader"], config, "train")
    for split in ("val", "test"):
        check_batches(data[f"{split}_loader"], config, split)

    model = build_model(config).eval()
    logits, rows = inspect_model(model, first)
    for batch, scores in ((first, logits), (last, model(last))):
        if scores.shape != (len(batch), config.num_classes) or not torch.isfinite(scores).all():
            raise ValueError("SimpleCNN 输出形状或数值异常")
        print(f"训练图片 {list(batch.shape)} -> logits {list(scores.shape)}")

    total = sum(p.numel() for p in model.parameters())
    head = sum(p.numel() for p in model.classifier.parameters())
    if sum(row[-1] for row in rows) != total:
        raise ValueError("逐层参数之和与模型总参数量不符")
    for name, kind, _, shape, params in rows:
        print(f"{name:14} {kind:10} {str(shape):24} {params:>10,}")
    print(f"总参数 {total:,}，卷积部分 {total - head:,}，分类头 {head:,} ({head / total:.2%})")

    output = PROJECT / config.output_dir / "model_layers.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["name", "type", "input_shape", "output_shape", "parameters"])
        writer.writerows(rows)
    print(output)


if __name__ == "__main__":
    main()
