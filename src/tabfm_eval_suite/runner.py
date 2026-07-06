"""
Benchmark runner utilities.
"""

from __future__ import annotations

import time
import tracemalloc
from dataclasses import asdict

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from tabfm_eval_suite.datasets import DatasetBundle
from tabfm_eval_suite.metrics import evaluate_classification, evaluate_regression
from tabfm_eval_suite.models import get_classification_models, get_regression_models


def _fit_predict_measure(model, X_train, X_test, y_train, task: str):
    """
    PURPOSE:
    Fit/predict with a model while measuring runtime and peak memory.

    INPUT:
    - model: sklearn-compatible estimator
    - X_train, X_test: feature tables
    - y_train: target vector
    - task: classification or regression

    OUTPUT:
    Tuple of predictions, predicted probabilities, elapsed seconds, and peak memory MB.

    CONSTRAINTS:
    - Memory measurement uses tracemalloc and captures Python allocation, not full GPU VRAM.
    """
    tracemalloc.start()
    start = time.perf_counter()

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    y_proba = None
    if task == "classification" and hasattr(model, "predict_proba"):
        try:
            y_proba = model.predict_proba(X_test)
        except Exception:
            y_proba = None

    elapsed = time.perf_counter() - start
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return y_pred, y_proba, elapsed, peak / (1024 * 1024)


def run_dataset_benchmark(
    dataset: DatasetBundle,
    random_state: int,
    test_size: float,
    include_tabfm: bool,
    include_xgboost: bool,
    include_catboost: bool,
) -> pd.DataFrame:
    """
    PURPOSE:
    Run all benchmark models on a single dataset.

    INPUT:
    - dataset: loaded DatasetBundle
    - random_state: deterministic seed
    - test_size: holdout fraction
    - include_tabfm: include TabFM if available
    - include_xgboost: include XGBoost if available
    - include_catboost: include CatBoost if available

    OUTPUT:
    DataFrame containing metrics, latency, and memory per model.

    CONSTRAINTS:
    - Uses one train/test split for speed.
    - For publication-grade results, extend to repeated cross-validation.
    """
    stratify = dataset.y if dataset.task == "classification" else None

    X_train, X_test, y_train, y_test = train_test_split(
        dataset.X,
        dataset.y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )

    if dataset.task == "classification":
        models = get_classification_models(
            X_train,
            include_tabfm=include_tabfm,
            include_xgboost=include_xgboost,
            include_catboost=include_catboost,
        )
    else:
        models = get_regression_models(
            X_train,
            include_tabfm=include_tabfm,
            include_xgboost=include_xgboost,
            include_catboost=include_catboost,
        )

    rows = []

    for model_name, model in models.items():
        print(f"Running {dataset.name} / {model_name}")

        try:
            y_pred, y_proba, elapsed, peak_mb = _fit_predict_measure(
                model, X_train, X_test, y_train, dataset.task
            )

            if dataset.task == "classification":
                metrics = evaluate_classification(y_test, y_pred, y_proba)
                primary_metric = metrics.get("roc_auc", np.nan)
            else:
                metrics = evaluate_regression(y_test, y_pred)
                primary_metric = metrics.get("rmse", np.nan)

            rows.append({
                "dataset": dataset.name,
                "task": dataset.task,
                "model": model_name,
                "n_rows": len(dataset.X),
                "n_features": dataset.X.shape[1],
                "train_rows": len(X_train),
                "test_rows": len(X_test),
                "seconds": elapsed,
                "peak_memory_mb": peak_mb,
                "primary_metric": primary_metric,
                **metrics,
            })

        except Exception as exc:
            rows.append({
                "dataset": dataset.name,
                "task": dataset.task,
                "model": model_name,
                "n_rows": len(dataset.X),
                "n_features": dataset.X.shape[1],
                "train_rows": len(X_train),
                "test_rows": len(X_test),
                "seconds": np.nan,
                "peak_memory_mb": np.nan,
                "primary_metric": np.nan,
                "error": str(exc),
            })

    return pd.DataFrame(rows)


def run_train_size_sweep(
    dataset: DatasetBundle,
    train_sizes: list[int],
    random_state: int,
    test_size: float,
    include_tabfm: bool,
    include_xgboost: bool,
    include_catboost: bool,
) -> pd.DataFrame:
    """
    PURPOSE:
    Evaluate model performance across different training-set sizes.

    INPUT:
    - dataset: loaded DatasetBundle
    - train_sizes: list of training row counts
    - random_state: deterministic seed
    - test_size: holdout fraction
    - include_tabfm: include TabFM if available
    - include_xgboost: include XGBoost if available
    - include_catboost: include CatBoost if available

    OUTPUT:
    DataFrame with metrics per model and train size.

    CONSTRAINTS:
    - Skips train sizes larger than the available training split.
    - Especially useful for testing low-data behaviour.
    """
    stratify = dataset.y if dataset.task == "classification" else None

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        dataset.X,
        dataset.y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )

    rows = []

    for train_size in train_sizes:
        if train_size >= len(X_train_full):
            continue

        sample = X_train_full.sample(n=train_size, random_state=random_state)
        X_train = sample
        y_train = y_train_full.loc[sample.index]

        if dataset.task == "classification" and y_train.nunique() < 2:
            continue

        if dataset.task == "classification":
            models = get_classification_models(
                X_train,
                include_tabfm=include_tabfm,
                include_xgboost=include_xgboost,
                include_catboost=include_catboost,
            )
        else:
            models = get_regression_models(
                X_train,
                include_tabfm=include_tabfm,
                include_xgboost=include_xgboost,
                include_catboost=include_catboost,
            )

        for model_name, model in models.items():
            print(f"Sweep {dataset.name} / {model_name} / train_size={train_size}")

            try:
                y_pred, y_proba, elapsed, peak_mb = _fit_predict_measure(
                    model, X_train, X_test, y_train, dataset.task
                )

                if dataset.task == "classification":
                    metrics = evaluate_classification(y_test, y_pred, y_proba)
                else:
                    metrics = evaluate_regression(y_test, y_pred)

                rows.append({
                    "dataset": dataset.name,
                    "task": dataset.task,
                    "model": model_name,
                    "train_size": train_size,
                    "seconds": elapsed,
                    "peak_memory_mb": peak_mb,
                    **metrics,
                })

            except Exception as exc:
                rows.append({
                    "dataset": dataset.name,
                    "task": dataset.task,
                    "model": model_name,
                    "train_size": train_size,
                    "seconds": np.nan,
                    "peak_memory_mb": np.nan,
                    "error": str(exc),
                })

    return pd.DataFrame(rows)
