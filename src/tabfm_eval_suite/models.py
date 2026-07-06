"""
Model factory utilities for tabular benchmark experiments.
"""

from __future__ import annotations

from typing import Any

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(X):
    """
    PURPOSE:
    Build a preprocessing pipeline for mixed numerical and categorical columns.

    INPUT:
    - X: pandas DataFrame containing tabular features.

    OUTPUT:
    A ColumnTransformer that imputes/scales numeric features and imputes/one-hot encodes categorical features.

    CONSTRAINTS:
    - Works best for classical scikit-learn models.
    - TabFM receives raw DataFrames through its own wrapper and should not use this preprocessor.
    """
    numeric_cols = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_cols = [col for col in X.columns if col not in numeric_cols]

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", categorical_pipe, categorical_cols),
        ],
        remainder="drop",
    )


def get_classification_models(X, include_tabfm: bool = True, include_xgboost: bool = False, include_catboost: bool = False) -> dict[str, Any]:
    """
    PURPOSE:
    Create classification benchmark models.

    INPUT:
    - X: training feature DataFrame, used to infer preprocessing columns.
    - include_tabfm: whether to try adding TabFM.
    - include_xgboost: whether to try adding XGBoost.
    - include_catboost: whether to try adding CatBoost.

    OUTPUT:
    Dictionary mapping model names to sklearn-compatible estimators.

    CONSTRAINTS:
    - TabFM is added only if installed correctly.
    - XGBoost/CatBoost are optional to keep base setup lightweight.
    """
    preprocessor = build_preprocessor(X)

    models: dict[str, Any] = {
        "LogisticRegression": Pipeline(
            steps=[
                ("prep", preprocessor),
                ("model", LogisticRegression(max_iter=3000)),
            ]
        ),
        "RandomForest": Pipeline(
            steps=[
                ("prep", preprocessor),
                ("model", RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)),
            ]
        ),
    }

    if include_xgboost:
        try:
            from xgboost import XGBClassifier

            models["XGBoost"] = Pipeline(
                steps=[
                    ("prep", preprocessor),
                    ("model", XGBClassifier(
                        n_estimators=300,
                        max_depth=6,
                        learning_rate=0.05,
                        subsample=0.9,
                        colsample_bytree=0.9,
                        eval_metric="logloss",
                        random_state=42,
                    )),
                ]
            )
        except ImportError:
            print("XGBoost requested but not installed. Skipping.")

    if include_catboost:
        try:
            from catboost import CatBoostClassifier

            models["CatBoost"] = Pipeline(
                steps=[
                    ("prep", preprocessor),
                    ("model", CatBoostClassifier(verbose=False, random_state=42)),
                ]
            )
        except ImportError:
            print("CatBoost requested but not installed. Skipping.")

    if include_tabfm:
        try:
            from tabfm import TabFMClassifier, tabfm_v1_0_0_pytorch as tabfm_v1_0_0

            tabfm_model = tabfm_v1_0_0.load(model_type="classification")
            models["TabFM"] = TabFMClassifier(model=tabfm_model)
        except Exception as exc:
            print(f"TabFM unavailable or failed to load. Skipping TabFM. Reason: {exc}")

    return models


def get_regression_models(X, include_tabfm: bool = True, include_xgboost: bool = False, include_catboost: bool = False) -> dict[str, Any]:
    """
    PURPOSE:
    Create regression benchmark models.

    INPUT:
    - X: training feature DataFrame, used to infer preprocessing columns.
    - include_tabfm: whether to try adding TabFM.
    - include_xgboost: whether to try adding XGBoost.
    - include_catboost: whether to try adding CatBoost.

    OUTPUT:
    Dictionary mapping model names to sklearn-compatible estimators.

    CONSTRAINTS:
    - TabFM is added only if installed correctly.
    - XGBoost/CatBoost are optional to keep base setup lightweight.
    """
    preprocessor = build_preprocessor(X)

    models: dict[str, Any] = {
        "Ridge": Pipeline(
            steps=[
                ("prep", preprocessor),
                ("model", Ridge()),
            ]
        ),
        "RandomForest": Pipeline(
            steps=[
                ("prep", preprocessor),
                ("model", RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)),
            ]
        ),
    }

    if include_xgboost:
        try:
            from xgboost import XGBRegressor

            models["XGBoost"] = Pipeline(
                steps=[
                    ("prep", preprocessor),
                    ("model", XGBRegressor(
                        n_estimators=300,
                        max_depth=6,
                        learning_rate=0.05,
                        subsample=0.9,
                        colsample_bytree=0.9,
                        random_state=42,
                    )),
                ]
            )
        except ImportError:
            print("XGBoost requested but not installed. Skipping.")

    if include_catboost:
        try:
            from catboost import CatBoostRegressor

            models["CatBoost"] = Pipeline(
                steps=[
                    ("prep", preprocessor),
                    ("model", CatBoostRegressor(verbose=False, random_state=42)),
                ]
            )
        except ImportError:
            print("CatBoost requested but not installed. Skipping.")

    if include_tabfm:
        try:
            from tabfm import TabFMRegressor, tabfm_v1_0_0_pytorch as tabfm_v1_0_0

            tabfm_model = tabfm_v1_0_0.load(model_type="regression")
            models["TabFM"] = TabFMRegressor(model=tabfm_model)
        except Exception as exc:
            print(f"TabFM unavailable or failed to load. Skipping TabFM. Reason: {exc}")

    return models
