"""
Run robustness stress tests.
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
from tabfm_eval_suite.stress import run_stress_tests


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
    Execute robustness stress tests.

    INPUT:
    Command-line argument pointing to configs/datasets.yaml.

    OUTPUT:
    stress_test_results.csv and updated analysis.md.

    CONSTRAINTS:
    - Stress tests may be slower with TabFM because each variant reruns all models.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/datasets.yaml")
    args = parser.parse_args()

    config_path = PROJECT_ROOT / args.config
    config = load_config(config_path)

    settings = config.get("settings", {})
    random_state = int(settings.get("random_state", 42))
    test_size = float(settings.get("test_size", 0.25))
    include_tabfm = bool(settings.get("include_tabfm", True))
    include_xgboost = bool(settings.get("include_xgboost", False))
    include_catboost = bool(settings.get("include_catboost", False))

    metric_dir = PROJECT_ROOT / "results" / "metrics"
    report_dir = PROJECT_ROOT / "results" / "reports"
    metric_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    stress_frames = []
    dataset_configs = config.get("classification", []) + config.get("regression", [])

    for dataset_cfg in dataset_configs:
        dataset = load_dataset(dataset_cfg)
        stress_result = run_stress_tests(
            dataset=dataset,
            random_state=random_state,
            test_size=test_size,
            include_tabfm=include_tabfm,
            include_xgboost=include_xgboost,
            include_catboost=include_catboost,
        )
        stress_frames.append(stress_result)

    stress_results = pd.concat(stress_frames, ignore_index=True) if stress_frames else pd.DataFrame()

    stress_path = metric_dir / "stress_test_results.csv"
    stress_results.to_csv(stress_path, index=False)

    benchmark_path = metric_dir / "benchmark_results.csv"
    sweep_path = metric_dir / "train_size_sweep.csv"

    benchmark_results = pd.read_csv(benchmark_path) if benchmark_path.exists() else pd.DataFrame()
    sweep_results = pd.read_csv(sweep_path) if sweep_path.exists() else pd.DataFrame()

    generate_markdown_analysis(
        benchmark_results=benchmark_results,
        sweep_results=sweep_results,
        stress_results=stress_results,
        output_path=report_dir / "analysis.md",
    )

    print("\nStress tests complete.")
    print(f"Stress results: {stress_path}")


if __name__ == "__main__":
    main()
