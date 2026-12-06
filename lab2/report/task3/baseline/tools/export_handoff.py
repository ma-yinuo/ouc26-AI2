"""Task 3 参照模型证据导出（成员 C）。

不修改 main.py / tasks/task3.py 入口，只复用现有模块：
- data.load_fashion_data      读取与 validate 完全相同的固定划分
- model.build_pipeline        复现参照模型与候选模型
- config.get_task_config      读取同一份配置

产出两处：
1) --report-dir  报告用精选表格（可入库）
2) --handoff-dir 逐样本验证预测、样本定位与错例 PNG（仅本地共享给组长，不入库）

用法（在 lab2 目录执行）：
    python report/task3/baseline/tools/export_handoff.py
"""
import argparse
import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split

LAB2 = Path(__file__).resolve().parents[4]          # .../lab2
PROJECT = LAB2 / "svm_project"
sys.path.insert(0, str(PROJECT))

from config import get_task_config, FASHION_NAMES          # noqa: E402
from data import load_fashion_data, read_idx              # noqa: E402
from model import build_pipeline                          # noqa: E402
from utils import save_json, save_table                   # noqa: E402

BASE_OUTPUT = PROJECT / "results/task3"                   # validate 基础运行目录
FILES = ["train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz",
         "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git_commit():
    try:
        commit = subprocess.run(["git", "-C", str(LAB2.parent), "rev-parse", "HEAD"],
                                capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(LAB2.parent), "status", "--porcelain"],
                               capture_output=True, text=True, check=True).stdout.strip()
        return commit, bool(dirty)
    except Exception as exc:                                # 非 git 环境也能导出
        return f"unavailable ({exc.__class__.__name__})", None


def rebuild_split(data_dir, seed, dev_size, val_ratio):
    """按 data.py 的规则重建训练集抽样索引，用于把验证集行号还原到官方训练文件行号。

    抽样过程完全由 seed 决定（numpy PCG64 + 分层等量抽样 + 一次 shuffle），
    重建后与 validate 保存的 indices.npz 逐元素比对，不一致即停止。
    """
    y = read_idx(Path(data_dir) / "train-labels-idx1-ubyte.gz")
    rng = np.random.default_rng(seed)
    per_class = dev_size // 10
    dev = np.concatenate([rng.choice(np.flatnonzero(y == k), per_class, replace=False)
                          for k in range(10)])
    rng.shuffle(dev)
    train, val = train_test_split(dev, test_size=val_ratio, stratify=y[dev],
                                  random_state=seed)
    with np.load(BASE_OUTPUT / "indices.npz") as f:
        saved_train, saved_val = f["train"], f["val"]
    if not (np.array_equal(train, saved_train) and np.array_equal(val, saved_val)):
        raise RuntimeError("重建的划分与 results/task3/indices.npz 不一致，终止导出")
    # train/val 保存的是官方训练文件中的行号，可直接用于回查原图
    return val


def scores(model, X):
    """取 SVC 的判决分数：需先用 Pipeline 前段做特征变换。"""
    features = X if len(model.steps) == 1 else model[:-1].transform(X)
    svc = model.steps[-1][1]
    decision = svc.decision_function(features)
    order = np.argsort(decision, axis=1)
    top1 = decision[np.arange(len(X)), order[:, -1]]
    margin = top1 - decision[np.arange(len(X)), order[:, -2]]
    return top1, margin


def export(handoff_dir, report_dir, data_dir=None):
    cfg = get_task_config(3, output=BASE_OUTPUT, data_dir=data_dir)
    bundle = load_fashion_data(cfg)
    selection = json.loads((BASE_OUTPUT / "selected_config.json").read_text(encoding="utf-8"))
    if bundle.signature != selection["data_fingerprint"]:
        raise RuntimeError("数据指纹与 validate 记录不一致")

    dev = rebuild_split(cfg.data_dir, cfg.seed, cfg.fashion_dev_size, cfg.fashion_val_ratio)
    X = read_idx(cfg.data_dir / "train-images-idx3-ubyte.gz")
    y = read_idx(cfg.data_dir / "train-labels-idx1-ubyte.gz")
    Xtr, ytr = bundle.train
    Xval, yval = bundle.validation
    # 验证集行号 -> 官方训练集行号；用于按行号回查原图与核对标签
    global_index = dev
    if not np.array_equal(y[global_index], yval):
        raise RuntimeError("样本定位与验证标签不匹配")

    settings = selection["pipeline_settings"]
    models = dict(selection["models"])                     # baseline / hog_reference / selected
    handoff_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    summary, class_rows, records = [], [], {}
    for name, params in models.items():
        model = build_pipeline(params, settings)
        model.fit(Xtr, ytr)
        pred = model.predict(Xval)
        top1, margin = scores(model, Xval)
        accuracy = accuracy_score(yval, pred)
        macro_f1 = f1_score(yval, pred, average="macro", zero_division=0)
        expected = (selection["validation_result"]["accuracy"]
                    if name == "selected" else None)
        if expected is not None and abs(accuracy - expected) > 1e-12:
            raise RuntimeError("复现的验证准确率与 validate 记录不一致")
        summary.append({"model": name, "parameters": json.dumps(params, sort_keys=True),
                        "dimensions": int(model.steps[-1][1].n_features_in_),
                        "accuracy": accuracy, "macro_f1": macro_f1,
                        "errors": int((pred != yval).sum())})
        records[name] = {"parameters": params,
                         "dimensions": int(model.steps[-1][1].n_features_in_),
                         "accuracy": accuracy, "macro_f1": macro_f1,
                         "errors": int((pred != yval).sum())}

        report = classification_report(yval, pred, labels=np.arange(10),
                                       target_names=FASHION_NAMES, output_dict=True,
                                       zero_division=0)
        for k, label in enumerate(FASHION_NAMES):
            class_rows.append({"model": name, "class_id": k, "label": label,
                               "precision": report[label]["precision"],
                               "recall": report[label]["recall"],
                               "f1": report[label]["f1-score"],
                               "support": report[label]["support"]})

        rows = [{"val_index": int(i), "global_train_index": int(global_index[i]),
                 "image_offset": int(16 + 784 * global_index[i]),
                 "label_offset": int(8 + global_index[i]),
                 "class_id": int(t), "class_name": FASHION_NAMES[int(t)],
                 "predicted_id": int(p), "predicted_name": FASHION_NAMES[int(p)],
                 "correct": bool(t == p), "score_top1": float(top1[i]),
                 "score_margin": float(margin[i])}
                for i, (t, p) in enumerate(zip(yval, pred))]
        # 逐样本预测只写入本机交接目录，报告目录只保留汇总表
        save_table(handoff_dir / f"predictions_{name}.csv", rows)

        wrong = np.flatnonzero(pred != yval)
        save_table(handoff_dir / f"errors_{name}.csv", [rows[i] for i in wrong])
        if name == "hog_reference":                        # 组长做错例分析所用的参照模型
            image_dir = handoff_dir / "images_hog_reference"
            image_dir.mkdir(exist_ok=True)
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            for i in wrong:
                fig, ax = plt.subplots(figsize=(2.2, 2.6))
                ax.imshow(X[global_index[i]], cmap="gray", vmin=0, vmax=255)
                ax.set_title(f"T:{FASHION_NAMES[int(yval[i])]}\n"
                             f"P:{FASHION_NAMES[int(pred[i])]}", fontsize=7)
                ax.set_xlabel(f"val {i} / global {global_index[i]}", fontsize=6)
                ax.set_xticks([]); ax.set_yticks([])
                fig.tight_layout()
                fig.savefig(image_dir / f"val{i:04d}_g{global_index[i]:05d}_"
                                        f"true{int(yval[i])}_pred{int(pred[i])}.png", dpi=110)
                plt.close(fig)

    save_table(report_dir / "results/per_class_validation.csv", class_rows)
    save_table(report_dir / "results/reference_summary.csv", summary)
    save_table(handoff_dir / "summary.csv", summary)

    commit, dirty = git_commit()
    reference = {
        "task": 3, "owner": "C", "generated": datetime.now().isoformat(timespec="seconds"),
        "reference_model": "hog_reference",
        "reference_note": "固定对照的 HOG 方案（HOG + linear + C=1），不依赖搜索，作为组长错例分析与 D 策略比较的共同参照",
        "selection_model": "selected",
        "selection_rule": selection["selection_rule"],
        "models": models,
        "metrics": records,
        "data": {"source": "Fashion-MNIST 官方 IDX.gz（zalandoresearch/fashion-mnist）",
                 "directory": str(cfg.data_dir.resolve()),
                 "files_sha256": {f: sha256(cfg.data_dir / f) for f in FILES},
                 "data_fingerprint": bundle.signature,
                 "seed": cfg.seed,
                 "official_train": 60000, "official_test": 10000,
                 "dev_sample": cfg.fashion_dev_size, "test_sample": cfg.fashion_test_size,
                 "split": {"train": len(ytr), "validation": len(yval),
                           "test": len(bundle.test[1]),
                           "rule": "每类等量分层抽样 1000/200；开发集 8:2 分层划分；seed 42"}},
        "pipeline_settings": settings,
        "class_names": FASHION_NAMES,
        "software": {"python": sys.version.split()[0],
                     "numpy": np.__version__,
                     "scikit-learn": __import__("sklearn").__version__,
                     "scikit-image": __import__("skimage").__version__},
        "git": {"commit": commit, "dirty_working_tree": dirty},
        "stages_run": "validate（成员 C 不运行 refit/test；测试集未参与任何选择）",
        "sample_locator": {"rule": "predictions_<model>.csv 的 global_train_index 即官方 "
                                   "train-images-idx3-ubyte.gz 解码后数组的行号；"
                                   "image_offset/label_offset 为解码缓冲区的字节偏移",
                           "rebuild": "见 export_handoff.py:rebuild_split，与 indices.npz 逐元素校验"}}
    save_json(handoff_dir / "reference_config.json", reference)
    save_json(report_dir / "results/reference_config.json", reference)
    print("handoff:", handoff_dir)
    print("report :", report_dir)
    for row in summary:
        print(f"{row['model']:14s} acc={row['accuracy']:.4f} macroF1={row['macro_f1']:.4f} "
              f"errors={row['errors']} dims={row['dimensions']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--handoff-dir", type=Path,
                        default=LAB2 / ".local/task3_reference_C")
    parser.add_argument("--report-dir", type=Path,
                        default=LAB2 / "report/task3/baseline")
    parser.add_argument("--data-dir", type=Path,
                        help="包含四个 Fashion-MNIST IDX.gz 文件的目录；与 validate 一致")
    args = parser.parse_args()
    data_dir = args.data_dir.resolve() if args.data_dir else None
    export(args.handoff_dir.resolve(), args.report_dir.resolve(), data_dir)
