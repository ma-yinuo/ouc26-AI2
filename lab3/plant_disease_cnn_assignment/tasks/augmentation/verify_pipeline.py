"""端到端联通自检：用 B 冻结代码 + 合成小图像验证 E1/A1 全流程与材料字段。

输出全部位于临时目录，绝不作为正式实验指标或结论。
运行（从 plant_disease_cnn_assignment 目录执行）：
  python -m tasks.augmentation.verify_pipeline
"""

from __future__ import annotations

import csv
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from .runner import DEFAULT_BASELINE_ROOT, LAB3_ROOT, SUMMARY_COLUMNS, run_experiment

CLASSES = ["angular_leaf_spot", "bean_rust", "healthy"]


def _find_baseline_root() -> Path:
    for candidate in (DEFAULT_BASELINE_ROOT, LAB3_ROOT / ".local" / "baseline"):
        if (candidate / "train.py").is_file() and (candidate / "data.py").is_file():
            return candidate
    raise FileNotFoundError("未找到 B 冻结基础包代码（train.py / data.py）")


def _make_fake_data(root: Path, rng: np.random.Generator) -> None:
    for split, n in (("train", 6), ("val", 3), ("test", 3)):
        for c, cname in enumerate(CLASSES):
            d = root / split / cname
            d.mkdir(parents=True, exist_ok=True)
            for i in range(n):
                base = np.full((64, 64, 3), 80 + 18 * c, dtype=np.uint8)
                base[10:40, 15:45] = rng.integers(40, 220, (30, 30, 3), dtype=np.uint8)
                Image.fromarray(base).save(d / f"{cname}_{i:02d}.jpg")


def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="lab3-a-pipeline-check-"))
    try:
        source = _find_baseline_root()
        baseline = tmp / "baseline"
        baseline.mkdir()
        for name in ("config.py", "data.py", "main.py", "records.py", "test.py",
                     "train.py", "transforms.py", "visualize.py"):
            shutil.copy2(source / name, baseline / name)
        shutil.copytree(source / "models", baseline / "models")
        data = baseline / "datasets" / "beans"
        _make_fake_data(data, np.random.default_rng(42))
        ckpt = tmp / "checkpoints"
        for exp_id in ("E1", "A1"):
            out = tmp / "experiments" / exp_id / "seed-42"
            run_experiment(
                exp_id, baseline_root=baseline, data_root=data, output_dir=out,
                checkpoint_root=ckpt, device="cpu", epochs=1,
                experiments_root=tmp / "experiments", smoke=True,
            )
            required = [
                "config.json", "history.csv", "run.json", "validation_predictions.csv",
                "checkpoint.md", "metrics.json", "predictions.csv", "confusion_matrix.csv",
                "summary.csv", "analysis.md",
                "figures/history.png", "figures/confusion_matrix.png",
                "figures/examples-correct.png", "figures/augmentation-preview.png",
            ]
            for rel in required:
                assert (out / rel).is_file(), f"{exp_id} 缺少 {rel}"
            assert (out / "figures/examples-wrong.png").is_file() or "无错分" in (out / "analysis.md").read_text(encoding="utf-8")
            with (out / "history.csv").open(encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            assert len(rows) == 1
            with (out / "summary.csv").open(encoding="utf-8-sig") as f:
                header = next(csv.reader(f))
            assert header == SUMMARY_COLUMNS, f"summary 列不符：{header}"
            cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
            assert cfg["augmentation"]["experiment_id"] == exp_id
            assert cfg["baseline_config"]["augmentation_strategy"] == ("reference" if exp_id == "E1" else "custom")
            print(f"[verify] {exp_id}: 全部材料与字段检查通过")
        print(f"[verify] 合成端到端自检通过，临时目录：{tmp}（非正式结果，可清理）")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
