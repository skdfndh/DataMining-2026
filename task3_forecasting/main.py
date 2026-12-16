"""任务3 · 气象时间序列预测。

运行方式：
    python -m task3_forecasting.main
"""

from __future__ import annotations

import argparse
from pathlib import Path

from common import DATA, OUT
from task3_forecasting.model import run_forecasting


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="任务3：气象时间序列 CO2 单步预测")
    parser.add_argument(
        "--weather",
        type=Path,
        default=DATA / "weather.csv",
        help="weather.csv 路径（默认：项目 data/weather.csv）",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUT / "task3",
        help="结果输出目录（默认：results/task3）",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    results = run_forecasting(args.weather, args.output_dir)
    metrics = results["metrics"]["primary_delta_ridge"]
    print("任务3完成：Residual Ridge Regression")
    print(f"  训练窗口: {results['windowing']['n_train_windows']}")
    print(f"  测试窗口: {results['windowing']['n_test_windows']}")
    print(f"  验证集选择 alpha: {results['model']['selected_alpha']:g}")
    print(
        "  测试集 RMSE / MAE / R2: "
        f"{metrics['rmse']:.4f} ppm / {metrics['mae']:.4f} ppm / {metrics['r2']:.4f}"
    )
    print(f"  结果目录: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
