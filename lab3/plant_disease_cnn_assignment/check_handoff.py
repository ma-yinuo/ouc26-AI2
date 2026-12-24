"""用三张验证图验收 E0，或传入自己的叶片图片做一次 CPU 推理。"""
import argparse
import csv
import json
from pathlib import Path

import torch
from PIL import Image

from config import Config
from main import load_checkpoint
from records import PROJECT, sha256
from transforms import build_transforms

RESULTS = PROJECT.parent / "experiments/E0/seed-42"


def main():
    parser = argparse.ArgumentParser(description="E0 检查点验收与单批推理")
    parser.add_argument("--checkpoint", type=Path, default=PROJECT / "outputs/E0-shared/best.pt")
    parser.add_argument("images", nargs="*", type=Path, help="留空时从每类选一张验证图")
    args = parser.parse_args()
    run = json.loads((RESULTS / "run.json").read_text(encoding="utf-8"))
    if not args.checkpoint.is_file():
        parser.error(f"未找到 {args.checkpoint}，请解压 E0 权重附件或指定 --checkpoint")
    if sha256(args.checkpoint) != run["checkpoint_sha256"]:
        raise ValueError("权重 SHA-256 与仓库中的 E0 记录不符，停止加载")
    model, state = load_checkpoint(args.checkpoint, torch.device("cpu"))
    if state["class_to_idx"] != run["class_to_idx"] or state["selected_epoch"] != run["selected_epoch"]:
        raise ValueError("类别映射或轮次与 E0 记录不一致")
    names = sorted(state["class_to_idx"], key=state["class_to_idx"].get)
    config = Config(**state["config"])
    _, transform = build_transforms(config)
    paths = args.images
    reference = []
    if not paths:
        # 从已保存的逐图预测取每类第一条，整批只有三张，不需要测试集。
        first = {}
        with (RESULTS / "validation_predictions.csv").open(encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                first.setdefault(int(row["true_label"]), row)
        for i in range(len(names)):
            paths.append(PROJECT / config.data_dir / first[i]["path"])
            reference.append(int(first[i]["pred_label"]))
    if len(paths) > config.batch_size:
        parser.error(f"一次最多输入 {config.batch_size} 张图")
    tensors = []
    for path in paths:
        with Image.open(path) as image:
            tensors.append(transform(image.convert("RGB")))
    batch = torch.stack(tensors)
    with torch.inference_mode():
        logits = model(batch)
        if logits.shape != (len(paths), len(names)) or not torch.isfinite(logits).all():
            raise ValueError("输出形状或数值异常")
        scores, predictions = logits.softmax(dim=1).max(dim=1)
    print(f"epoch={state['selected_epoch']}  {list(batch.shape)} -> {list(logits.shape)}")
    for path, label, score in zip(paths, predictions.tolist(), scores.tolist()):
        print(f"{path.name}  {names[label]}  {score:.2%}")
    if reference:
        if predictions.tolist() != reference:
            raise ValueError("预测与验证记录不符，请核查图片和预处理")
        print("PASS: E0 小批次预测与验证记录一致")


if __name__ == "__main__":
    main()
