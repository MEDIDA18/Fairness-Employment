"""Interpretable and boosted classifiers for employment prediction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


@dataclass
class TrainedModel:
    name: str
    pipeline: Pipeline | XGBClassifier
    y_prob: np.ndarray
    y_pred: np.ndarray


def train_logistic_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int = 42,
) -> Pipeline:
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    random_state=random_state,
                    class_weight="balanced",
                ),
            ),
        ]
    )
    model.fit(X_train, y_train)
    return model


def train_xgboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int = 42,
) -> XGBClassifier:
    pos = y_train.sum()
    neg = len(y_train) - pos
    scale_pos_weight = neg / pos if pos else 1.0

    model = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def evaluate_model(
    name: str,
    model: Pipeline | XGBClassifier,
    X_test: np.ndarray,
    threshold: float = 0.5,
) -> TrainedModel:
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)
    return TrainedModel(name=name, pipeline=model, y_prob=y_prob, y_pred=y_pred)


def logistic_coefficients(model: Pipeline, feature_names: list[str]) -> pd.DataFrame:
    coefs = model.named_steps["clf"].coef_.ravel()
    return (
        pd.DataFrame({"feature": feature_names, "coefficient": coefs})
        .sort_values("coefficient", key=abs, ascending=False)
        .reset_index(drop=True)
    )
