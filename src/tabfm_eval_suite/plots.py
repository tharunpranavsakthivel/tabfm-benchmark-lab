"""
Plotting utilities for benchmark results.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_classification_scores(results: pd.DataFrame, output_path: Path) -> None:
    """
    PURPOSE:
    Save a bar chart for classification ROC-AUC or accuracy.

    INPUT:
    - results: benchmark results DataFrame
    - output_path: destination PNG path

    OUTPUT:
    PNG chart saved to disk.

    CONSTRAINTS:
    - Uses ROC-AUC where available, otherwise accuracy.
    - Does not set custom colors, keeping matplotlib defaults.
    """
    df = results[results["task"] == "classification"].copy()
    if df.empty:
        return

    metric = "roc_auc" if "roc_auc" in df.columns and df["roc_auc"].notna().any() else "accuracy"
    pivot = df.pivot_table(index="model", values=metric, aggfunc="mean").sort_values(metric)

    ax = pivot.plot(kind="barh", legend=False)
    ax.set_title(f"Classification performance ({metric})")
    ax.set_xlabel(metric)
    ax.set_ylabel("Model")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_regression_scores(results: pd.DataFrame, output_path: Path) -> None:
    """
    PURPOSE:
    Save a bar chart for regression RMSE.

    INPUT:
    - results: benchmark results DataFrame
    - output_path: destination PNG path

    OUTPUT:
    PNG chart saved to disk.

    CONSTRAINTS:
    - Lower RMSE is better.
    """
    df = results[results["task"] == "regression"].copy()
    if df.empty or "rmse" not in df.columns:
        return

    pivot = df.pivot_table(index="model", values="rmse", aggfunc="mean").sort_values("rmse", ascending=False)

    ax = pivot.plot(kind="barh", legend=False)
    ax.set_title("Regression performance (RMSE, lower is better)")
    ax.set_xlabel("RMSE")
    ax.set_ylabel("Model")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_latency(results: pd.DataFrame, output_path: Path) -> None:
    """
    PURPOSE:
    Save a latency comparison chart.

    INPUT:
    - results: benchmark results DataFrame
    - output_path: destination PNG path

    OUTPUT:
    PNG chart saved to disk.

    CONSTRAINTS:
    - Runtime combines fitting and prediction for sklearn models.
    - For TabFM, fit mainly prepares preprocessing/context; no weight updates occur.
    """
    if results.empty or "seconds" not in results.columns:
        return

    pivot = results.pivot_table(index="model", values="seconds", aggfunc="mean").sort_values("seconds", ascending=False)

    ax = pivot.plot(kind="barh", legend=False)
    ax.set_title("Runtime comparison")
    ax.set_xlabel("Seconds")
    ax.set_ylabel("Model")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_train_size_sweep(results: pd.DataFrame, output_path: Path) -> None:
    """
    PURPOSE:
    Save a line chart showing performance across train sizes.

    INPUT:
    - results: train-size sweep DataFrame
    - output_path: destination PNG path

    OUTPUT:
    PNG chart saved to disk.

    CONSTRAINTS:
    - For classification uses ROC-AUC if available, otherwise accuracy.
    - For regression uses RMSE.
    """
    if results.empty:
        return

    for task in results["task"].dropna().unique():
        df = results[results["task"] == task].copy()

        if task == "classification":
            metric = "roc_auc" if "roc_auc" in df.columns and df["roc_auc"].notna().any() else "accuracy"
            ylabel = metric
        else:
            metric = "rmse"
            ylabel = "RMSE"

        if metric not in df.columns:
            continue

        plt.figure()
        for model_name, group in df.groupby("model"):
            group = group.sort_values("train_size")
            plt.plot(group["train_size"], group[metric], marker="o", label=model_name)

        plt.title(f"Train-size sweep: {task}")
        plt.xlabel("Training rows")
        plt.ylabel(ylabel)
        plt.legend()
        plt.tight_layout()

        task_path = output_path.parent / f"{output_path.stem}_{task}{output_path.suffix}"
        plt.savefig(task_path, dpi=200)
        plt.close()
