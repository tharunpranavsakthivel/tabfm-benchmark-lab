"""
Run main benchmarks and train-size sweeps.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from tabfm_eval_suite.analysis import generate_markdown_analysis
from tabfm_eval_suite.datasets import load_dataset
from tabfm_eval_suite.plots import (
    plot_classification_scores,
    plot_latency,
    plot_regression_scores,
    plot_train_size_sweep,
)
from tabfm_eval_suite.runner import run_dataset_benchmark, run_train_size_sweep


def load_config(path: Path) -> dict:
    """
    PURPOSE:
    Load YAML experiment configuration.

    INPUT:
    - path: YAML config path.

    OUTPUT:
    Parsed config dictionary.

    CONSTRAINTS:
    - Requires valid YAML syntax.
    """
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def main() -> None:
    """
    PURPOSE:
    Execute the benchmark pipeline.

    INPUT:
    Command-line argument pointing to configs/datasets.yaml.

    OUTPUT:
    CSV metrics, PNG plots, and markdown analysis report.

    CONSTRAINTS:
    - Internet may be required for OpenML datasets or TabFM weight downloads.
    - TabFM is skipped gracefully if unavailable.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/datasets.yaml")
    args = parser.parse_args()

    config_path = PROJECT_ROOT / args.config
    config = load_config(config_path)

    settings = config.get("settings", {})
    random_state = int(settings.get("random_state", 42))
    test_size = float(settings.get("test_size", 0.25))
    train_sizes = settings.get("train_sizes", [32, 64, 128, 512])
    include_tabfm = bool(settings.get("include_tabfm", True))
    include_xgboost = bool(settings.get("include_xgboost", False))
    include_catboost = bool(settings.get("include_catboost", False))

    metric_dir = PROJECT_ROOT / "results" / "metrics"
    plot_dir = PROJECT_ROOT / "results" / "plots"
    report_dir = PROJECT_ROOT / "results" / "reports"
    metric_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    benchmark_frames = []
    sweep_frames = []

    dataset_configs = config.get("classification", []) + config.get("regression", [])

    for dataset_cfg in dataset_configs:
        dataset = load_dataset(dataset_cfg)

        benchmark = run_dataset_benchmark(
            dataset=dataset,
            random_state=random_state,
            test_size=test_size,
            include_tabfm=include_tabfm,
            include_xgboost=include_xgboost,
            include_catboost=include_catboost,
        )
        benchmark_frames.append(benchmark)

        sweep = run_train_size_sweep(
            dataset=dataset,
            train_sizes=train_sizes,
            random_state=random_state,
            test_size=test_size,
            include_tabfm=include_tabfm,
            include_xgboost=include_xgboost,
            include_catboost=include_catboost,
        )
        sweep_frames.append(sweep)

    benchmark_results = pd.concat(benchmark_frames, ignore_index=True) if benchmark_frames else pd.DataFrame()
    sweep_results = pd.concat(sweep_frames, ignore_index=True) if sweep_frames else pd.DataFrame()
    stress_results = pd.DataFrame()

    benchmark_path = metric_dir / "benchmark_results.csv"
    sweep_path = metric_dir / "train_size_sweep.csv"
    stress_path = metric_dir / "stress_test_results.csv"

    benchmark_results.to_csv(benchmark_path, index=False)
    sweep_results.to_csv(sweep_path, index=False)
    stress_results.to_csv(stress_path, index=False)

    plot_classification_scores(benchmark_results, plot_dir / "classification_score.png")
    plot_regression_scores(benchmark_results, plot_dir / "regression_score.png")
    plot_latency(benchmark_results, plot_dir / "latency.png")
    plot_train_size_sweep(sweep_results, plot_dir / "train_size_sweep.png")

    generate_markdown_analysis(
        benchmark_results=benchmark_results,
        sweep_results=sweep_results,
        stress_results=stress_results,
        output_path=report_dir / "analysis.md",
    )

    print("\nBenchmark complete.")
    print(f"Metrics: {benchmark_path}")
    print(f"Sweep:   {sweep_path}")
    print(f"Report:  {report_dir / 'analysis.md'}")


if __name__ == "__main__":
    main()
