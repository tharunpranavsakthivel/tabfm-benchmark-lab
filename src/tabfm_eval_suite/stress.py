"""
Stress tests for tabular model robustness.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tabfm_eval_suite.datasets import DatasetBundle
from tabfm_eval_suite.runner import run_dataset_benchmark


def shuffle_rows_columns(dataset: DatasetBundle, random_state: int) -> DatasetBundle:
    """
    PURPOSE:
    Create a row/column shuffled copy of a dataset.

    INPUT:
    - dataset: original DatasetBundle
    - random_state: deterministic seed

    OUTPUT:
    DatasetBundle with shuffled row order and feature column order.

    CONSTRAINTS:
    - Target y is shuffled consistently with X rows.
    - This tests whether results are stable under order changes.
    """
    rng = np.random.default_rng(random_state)
    row_idx = rng.permutation(len(dataset.X))
    col_order = rng.permutation(dataset.X.columns)

    X_new = dataset.X.iloc[row_idx][list(col_order)].reset_index(drop=True)
    y_new = dataset.y.iloc[row_idx].reset_index(drop=True)

    return DatasetBundle(
        name=f"{dataset.name}_row_col_shuffle",
        task=dataset.task,
        X=X_new,
        y=y_new,
        target_name=dataset.target_name,
    )


def inject_missing_values(dataset: DatasetBundle, missing_rate: float, random_state: int) -> DatasetBundle:
    """
    PURPOSE:
    Inject random missing values into feature columns.

    INPUT:
    - dataset: original DatasetBundle
    - missing_rate: fraction of cells to replace with NaN
    - random_state: deterministic seed

    OUTPUT:
    DatasetBundle with missing values inserted into X.

    CONSTRAINTS:
    - Does not modify target values.
    - Missingness is completely random, not domain-realistic.
    """
    rng = np.random.default_rng(random_state)
    X_new = dataset.X.copy()
    mask = rng.random(X_new.shape) < missing_rate
    X_new = X_new.mask(mask)

    return DatasetBundle(
        name=f"{dataset.name}_missing_{int(missing_rate * 100)}pct",
        task=dataset.task,
        X=X_new,
        y=dataset.y.copy(),
        target_name=dataset.target_name,
    )


def add_high_cardinality_column(dataset: DatasetBundle, cardinality: int, random_state: int) -> DatasetBundle:
    """
    PURPOSE:
    Add a synthetic high-cardinality categorical column.

    INPUT:
    - dataset: original DatasetBundle
    - cardinality: number of unique categories
    - random_state: deterministic seed

    OUTPUT:
    DatasetBundle with one extra categorical column.

    CONSTRAINTS:
    - Synthetic column is randomly assigned and should not improve signal.
    - Useful for testing whether models overfit noisy business-style IDs.
    """
    rng = np.random.default_rng(random_state)
    X_new = dataset.X.copy()
    X_new["synthetic_customer_segment_id"] = [
        f"segment_{idx}" for idx in rng.integers(0, cardinality, size=len(X_new))
    ]

    return DatasetBundle(
        name=f"{dataset.name}_high_cardinality_{cardinality}",
        task=dataset.task,
        X=X_new,
        y=dataset.y.copy(),
        target_name=dataset.target_name,
    )


def run_stress_tests(
    dataset: DatasetBundle,
    random_state: int,
    test_size: float,
    include_tabfm: bool,
    include_xgboost: bool,
    include_catboost: bool,
) -> pd.DataFrame:
    """
    PURPOSE:
    Run robustness stress tests on a dataset.

    INPUT:
    - dataset: original DatasetBundle
    - random_state: deterministic seed
    - test_size: holdout fraction
    - include_tabfm: include TabFM if available
    - include_xgboost: include XGBoost if available
    - include_catboost: include CatBoost if available

    OUTPUT:
    DataFrame with stress-test benchmark metrics.

    CONSTRAINTS:
    - Stress tests are simple probes, not full causal robustness evaluations.
    """
    variants = [
        ("row_col_shuffle", shuffle_rows_columns(dataset, random_state)),
        ("missing_10pct", inject_missing_values(dataset, 0.10, random_state)),
        ("high_cardinality", add_high_cardinality_column(dataset, 500, random_state)),
    ]

    frames = []

    for stress_name, variant in variants:
        result = run_dataset_benchmark(
            variant,
            random_state=random_state,
            test_size=test_size,
            include_tabfm=include_tabfm,
            include_xgboost=include_xgboost,
            include_catboost=include_catboost,
        )
        result["stress_test"] = stress_name
        result["original_dataset"] = dataset.name
        frames.append(result)

    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
