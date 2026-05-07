"""Shared training + evaluation for California housing models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import (
    Lasso,
    LinearRegression,
    LogisticRegression,
    Ridge,
)
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42


def load_data() -> tuple[pd.DataFrame, np.ndarray]:
    bunch = fetch_california_housing(as_frame=True)
    X = bunch.frame.drop(columns=["MedHouseVal"])
    y = bunch.frame["MedHouseVal"].to_numpy()
    return X, y


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def build_regressors() -> list[tuple[str, object]]:
    return [
        ("Linear regression", LinearRegression()),
        ("Ridge", Ridge(alpha=1.0, random_state=RANDOM_STATE)),
        ("Lasso", Lasso(alpha=0.01, random_state=RANDOM_STATE, max_iter=10_000)),
        ("KNN regressor (k=5)", KNeighborsRegressor(n_neighbors=5, weights="distance")),
        (
            "Polynomial + Ridge (deg 2)",
            Pipeline(
                [
                    ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                    ("ridge", Ridge(alpha=10.0, random_state=RANDOM_STATE)),
                ]
            ),
        ),
    ]


def build_classifiers() -> list[tuple[str, object]]:
    return [
        ("KNN (k=11)", KNeighborsClassifier(n_neighbors=11, weights="distance")),
        ("Gaussian Naive Bayes", GaussianNB()),
        ("Logistic regression", LogisticRegression(max_iter=5_000, random_state=RANDOM_STATE)),
        ("Decision tree (depth 6)", DecisionTreeClassifier(max_depth=6, random_state=RANDOM_STATE)),
    ]


@dataclass
class ModelBundle:
    scaler: StandardScaler
    feature_columns: list[str]
    slider_bounds: dict[str, tuple[float, float]]
    median_train: float
    regressors: dict[str, object]
    classifiers: dict[str, object]
    reg_metrics: pd.DataFrame
    clf_metrics: pd.DataFrame


def train_bundle() -> ModelBundle:
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    median_train = float(np.median(y_train))
    y_train_cls = (y_train > median_train).astype(int)
    y_test_cls = (y_test > median_train).astype(int)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # Slider ranges: train min/max (stable for UI)
    bounds = {c: (float(X_train[c].min()), float(X_train[c].max())) for c in X.columns}

    regressors: dict[str, object] = {}
    reg_rows: list[dict[str, float | str]] = []
    for name, model in build_regressors():
        model.fit(X_train_s, y_train)
        pred = model.predict(X_test_s)
        m = regression_metrics(y_test, pred)
        regressors[name] = model
        reg_rows.append({"Model": name, **m})

    classifiers: dict[str, object] = {}
    clf_rows: list[dict[str, float | str]] = []
    for name, clf in build_classifiers():
        clf.fit(X_train_s, y_train_cls)
        pred_c = clf.predict(X_test_s)
        acc = accuracy_score(y_test_cls, pred_c)
        f1 = f1_score(y_test_cls, pred_c, average="binary")
        classifiers[name] = clf
        clf_rows.append({"Model": name, "Accuracy": acc, "F1": f1})

    return ModelBundle(
        scaler=scaler,
        feature_columns=list(X.columns),
        slider_bounds=bounds,
        median_train=median_train,
        regressors=regressors,
        classifiers=classifiers,
        reg_metrics=pd.DataFrame(reg_rows),
        clf_metrics=pd.DataFrame(clf_rows),
    )
