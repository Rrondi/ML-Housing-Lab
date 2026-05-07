"""
California housing: preprocessing + regression + classification (CLI).

Run: pip install -r requirements.txt && python main.py
"""

from __future__ import annotations

from housing_train import build_classifiers, build_regressors, load_data, regression_metrics, RANDOM_STATE

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler


def print_section(title: str) -> None:
    print()
    print("=" * len(title))
    print(title)
    print("=" * len(title))


def main() -> None:
    X, y = load_data()

    print_section("Data")
    print(f"Samples: {len(X)}, features: {X.shape[1]}")
    print("Feature names:", list(X.columns))

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
    )

    price_median_train = float(np.median(y_train))
    y_train_cls = (y_train > price_median_train).astype(int)
    y_test_cls = (y_test > price_median_train).astype(int)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    print_section("Regression (target = MedHouseVal, scaled features)")
    for name, model in build_regressors():
        model.fit(X_train_s, y_train)
        pred = model.predict(X_test_s)
        m = regression_metrics(y_test, pred)
        print(f"{name:32}  RMSE={m['RMSE']:.4f}  MAE={m['MAE']:.4f}  R2={m['R2']:.4f}")

    print_section(
        f"Classification (label = price > train median = {price_median_train:.4f})"
    )
    for name, clf in build_classifiers():
        clf.fit(X_train_s, y_train_cls)
        pred_c = clf.predict(X_test_s)
        acc = accuracy_score(y_test_cls, pred_c)
        f1 = f1_score(y_test_cls, pred_c, average="binary")
        print(f"{name:32}  accuracy={acc:.4f}  F1={f1:.4f}")

    knn = KNeighborsClassifier(n_neighbors=11, weights="distance")
    knn.fit(X_train_s, y_train_cls)
    cm = confusion_matrix(y_test_cls, knn.predict(X_test_s))
    print_section("Confusion matrix (KNN, rows=true, cols=pred)")
    print(cm)

    print_section("Classification report (Logistic regression)")
    lr = LogisticRegression(max_iter=5_000, random_state=RANDOM_STATE)
    lr.fit(X_train_s, y_train_cls)
    print(classification_report(y_test_cls, lr.predict(X_test_s), digits=4))


if __name__ == "__main__":
    main()
