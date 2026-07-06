"""
Metric utilities for benchmark experiments.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error
)


def evaluate_classification(y_true, y_pred, y_proba=None) -> dict[str, float]:
    """
    PURPOSE:
    Compute classification metrics.

    INPUT:
    - y_true: true labels
    - y_pred: predicted labels
    - y_proba: optional predicted probabilities

    OUTPUT:
    Dictionary with accuracy, ROC-AUC, log-loss, and Brier score where available.

    CONSTRAINTS:
    - ROC-AUC and Brier score are most meaningful for binary classification.
    - Multiclass support uses weighted OVR ROC-AUC where possible.
    """
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "roc_auc": np.nan,
        "log_loss": np.nan,
        "brier_score": np.nan,
    }

    if y_proba is not None:
        try:
            metrics["log_loss"] = log_loss(y_true, y_proba)
        except Exception:
            pass

        try:
            if y_proba.ndim == 2 and y_proba.shape[1] == 2:
                positive_proba = y_proba[:, 1]
                metrics["roc_auc"] = roc_auc_score(y_true, positive_proba)
                metrics["brier_score"] = brier_score_loss(y_true, positive_proba)
            else:
                metrics["roc_auc"] = roc_auc_score(y_true, y_proba, multi_class="ovr", average="weighted")
        except Exception:
            pass

    return metrics


def evaluate_regression(y_true, y_pred) -> dict[str, float]:
    """
    PURPOSE:
    Compute regression metrics.

    INPUT:
    - y_true: true continuous targets
    - y_pred: predicted continuous targets

    OUTPUT:
    Dictionary with RMSE, MAE, and R2.

    CONSTRAINTS:
    - Compatible with newer scikit-learn versions where mean_squared_error no longer accepts squared=False.
    """
    if root_mean_squared_error is not None:
        rmse = root_mean_squared_error(y_true, y_pred)
    else:
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))

    return {
        "rmse": rmse,
        "mae": mean_absolute_error(y_true, y_pred),
        "r2": r2_score(y_true, y_pred),
    }