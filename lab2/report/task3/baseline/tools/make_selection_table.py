"""把 validate 的原始 CSV 整理成报告可直接引用的选参表（成员 C）。

只读 results/task3 与 results/task3_extended，不训练模型。
输出 report/task3/baseline/results/selection_table.csv。
"""
import argparse
import json
from pathlib import Path

import pandas as pd

LAB2 = Path(__file__).resolve().parents[4]
BASE = LAB2 / "svm_project/results/task3"
EXT = LAB2 / "svm_project/results/task3_extended"


def expand(path, stage):
    df = pd.read_csv(path, encoding="utf-8-sig")
    rows = []
    for i, row in df.iterrows():
        cfg = json.loads(row["parameters"])
        rows.append({
            "stage": stage, "candidate": i, "feature": cfg.get("feature"),
            "kernel": cfg.get("kernel"), "C": cfg.get("C"),
            "gamma": cfg.get("gamma", ""), "standardize": cfg.get("standardize", False),
            "pca": cfg.get("pca", ""), "dimensions": int(row["dimensions"]),
            "accuracy": round(float(row["accuracy"]), 4),
            "macro_f1": round(float(row["macro_f1"]), 4),
            "fit_seconds": round(float(row["fit_seconds"]), 2)})
    return pd.DataFrame(rows)


def main(out):
    base = expand(BASE / "search_validation.csv", "fixed+search")
    ext = expand(EXT / "search_validation.csv", "task2-methods")
    ext = ext[ext["standardize"].astype(str).str.lower() == "true"]
    table = pd.concat([base, ext], ignore_index=True)
    best = base.loc[base["macro_f1"].idxmax()]
    table["selected"] = ((table["stage"] == "fixed+search")
                         & (table["macro_f1"] == best["macro_f1"])
                         & (table["feature"] == best["feature"]))
    table["selected"] = table["selected"].map({True: "yes", False: ""})
    ref = table[(table["feature"] == "hog") & (table["C"] == 1)
                & (table["stage"] == "fixed+search")]
    table["reference"] = ""
    if len(ref):
        table.loc[ref.index[0], "reference"] = "yes"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False, encoding="utf-8-sig")
    print(table.to_string(index=False))
    print("->", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path,
                        default=LAB2 / "report/task3/baseline/results/selection_table.csv")
    main(parser.parse_args().out.resolve())
