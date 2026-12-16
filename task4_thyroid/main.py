"""任务4 · 无监督疾病判断。

运行方式：
    python -m task4_thyroid.main
"""

from __future__ import annotations

import argparse
from pathlib import Path

from common import DATA, OUT
from task4_thyroid.model import run_thyroid


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="任务4：甲状腺疾病无监督判断")
    parser.add_argument(
        "--thyroid",
        type=Path,
        default=DATA / "thyroid.zip",
        help="thyroid.zip 路径（默认：项目 data/thyroid.zip）",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUT / "task4",
        help="结果输出目录（默认：results/task4）",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    results = run_thyroid(args.thyroid, args.output_dir)
    primary = results["metrics"]["primary"]
    threshold_metrics = primary["at_threshold"]
    print("任务4完成：Robust Diagonal Gaussian Anomaly Detector")
    print(
        "  测试集 ROC-AUC / Average Precision: "
        f"{primary['ranking']['roc_auc']:.4f} / "
        f"{primary['ranking']['average_precision']:.4f}"
    )
    print(
        "  阈值下 Precision / Recall / Specificity / F1: "
        f"{threshold_metrics['precision']:.4f} / "
        f"{threshold_metrics['recall']:.4f} / "
        f"{threshold_metrics['specificity']:.4f} / "
        f"{threshold_metrics['f1']:.4f}"
    )
    print(f"  结果目录: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
