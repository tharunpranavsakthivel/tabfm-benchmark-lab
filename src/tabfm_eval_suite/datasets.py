"""
Dataset loading utilities for tabfm-eval-suite.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.datasets import load_breast_cancer, fetch_california_housing, fetch_openml


@dataclass
class DatasetBundle:
    """
    PURPOSE:
    Store a loaded benchmark dataset in a consistent structure.

    INPUT:
    - name: dataset name
    - task: classification or regression
    - X: feature table
    - y: target vector
    - target_name: target column name

    OUTPUT:
    A typed dataset container used by benchmark runners.

    CONSTRAINTS:
    X must be a pandas DataFrame and y must be a pandas Series.
    """
    name: str
    task: str
    X: pd.DataFrame
    y: pd.Series
    target_name: str


def load_dataset(dataset_cfg: dict[str, Any]) -> DatasetBundle:
    """
    PURPOSE:
    Load a dataset from sklearn or OpenML based on config.

    INPUT:
    - dataset_cfg: dictionary with name, source, task, target, and optional max_rows.

    OUTPUT:
    DatasetBundle containing X, y, task, and target metadata.

    CONSTRAINTS:
    - OpenML requires internet access.
    - Some OpenML datasets may require additional cleaning.
    """
    source = dataset_cfg["source"]
    name = dataset_cfg["name"]
    task = dataset_cfg["task"]
    target = dataset_cfg.get("target", "target")
    max_rows = dataset_cfg.get("max_rows")

    if source == "sklearn" and name == "breast_cancer":
        data = load_breast_cancer(as_frame=True)
        X = data.data
        y = data.target.rename(target)

    elif source == "sklearn" and name == "california_housing":
        data = fetch_california_housing(as_frame=True)
        X = data.data
        y = data.target.rename(target)

    elif source == "openml":
        version = dataset_cfg.get("version", "active")
        data = fetch_openml(name=name, version=version, as_frame=True)
        X = data.data
        y = data.target.rename(target)

    else:
        raise ValueError(f"Unsupported dataset source/name combination: {source}/{name}")

    if max_rows is not None and len(X) > int(max_rows):
        X = X.iloc[: int(max_rows)].reset_index(drop=True)
        y = y.iloc[: int(max_rows)].reset_index(drop=True)

    return DatasetBundle(
        name=name,
        task=task,
        X=pd.DataFrame(X).reset_index(drop=True),
        y=pd.Series(y).reset_index(drop=True),
        target_name=target,
    )
