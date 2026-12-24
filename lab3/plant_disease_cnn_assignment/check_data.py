"""核查 Beans 官方划分。在工程目录运行 python check_data.py，结果写入 outputs/data_audit/。"""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from PIL import Image, UnidentifiedImageError
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from config import Config
from transforms import train_tf, val_tf

PROJECT = Path(__file__).resolve().parent
CLASSES = {"angular_leaf_spot", "bean_rust", "healthy"}
STRAY = "train/healthy/healthy_train.120tore"


def audit(root, config):
    """按 ImageFolder 实际顺序解码，发现未识别文件、映射差异或损坏图片时停止。"""
    rows, excluded, seen = [], [], {}
    mapping = None
    splits = {}
    for split in ("train", "val", "test"):
        folder = root / split
        dataset = ImageFolder(folder, transform=train_tf if split == "train" else val_tf)
        if mapping is None:
            mapping = dataset.class_to_idx
        if set(dataset.classes) != CLASSES or dataset.class_to_idx != mapping:
            raise ValueError(f"{split} 类别或编号不一致，实际为 {dataset.class_to_idx}")

        # ImageFolder 会跳过不认识的扩展名，也要检查原目录里这些文件的内容。
        selected = {Path(name) for name, _ in dataset.samples}
        for path in sorted(p for p in folder.rglob("*") if p.is_file() and p not in selected):
            relative = path.relative_to(root).as_posix()
            try:
                with Image.open(path) as image:
                    image.load()
            except UnidentifiedImageError:
                if relative == STRAY:
                    excluded.append({"path": relative, "reason": "UnidentifiedImageError"})
                    continue
                raise
            raise ValueError(f"发现 ImageFolder 未加载的图片，请核实 {relative}")

        counts = Counter()
        for name, label in dataset.samples:
            path = Path(name)
            relative = path.relative_to(root).as_posix()
            with Image.open(path) as image:
                image.load()  # 强制解码全部像素，不能只检查文件后缀或图像头。
                width, height = image.size
                mode = image.mode
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in seen:
                raise ValueError(f"文件内容重复，请核实 {seen[digest]} 和 {relative}")
            seen[digest] = relative
            category = dataset.classes[label]
            counts[category] += 1
            rows.append((relative, split, category, label, width, height, mode, digest))

        # 只检查一个固定批次的预处理结果，不训练模型、不打乱验证和测试数据。
        images, labels = next(iter(DataLoader(dataset, batch_size=config.batch_size)))
        n = min(config.batch_size, len(dataset))
        if images.shape != (n, 3, config.image_size, config.image_size) or labels.shape != (n,):
            raise ValueError(f"{split} 批次形状不符合预期 {images.shape}, {labels.shape}")
        splits[split] = {"count": len(dataset), "class_counts": dict(counts),
                         "images": list(images.shape), "labels": list(labels.shape)}
    summary = {
        "class_to_idx": mapping, "splits": splits, "valid_count": len(rows),
        "source_formats": dict(Counter(f"{w}x{h} {mode}" for _, _, _, _, w, h, mode, _ in rows)),
        "unique_sha256": len(seen), "excluded": excluded,
    }
    return rows, summary


def main():
    config = Config()
    rows, summary = audit(PROJECT / config.data_dir, config)
    output = PROJECT / config.output_dir / "data_audit"
    output.mkdir(parents=True, exist_ok=True)
    with (output / "data_manifest.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["path", "split", "class_name", "class_idx", "width", "height", "mode", "sha256"])
        writer.writerows(rows)
    result = json.dumps(summary, ensure_ascii=False, indent=2)
    (output / "data_audit.json").write_text(result + "\n", encoding="utf-8")
    print(result)
    print(output)


if __name__ == "__main__":
    main()
