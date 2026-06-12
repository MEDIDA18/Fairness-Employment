"""Fairness metrics: error rates, calibration, and threshold behaviour."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, confusion_matrix, roc_auc_score

from .data import race_label


@dataclass
class GroupMetrics:
    race_code: int
    race: str
    n: int
    accuracy: float
    tpr: float
    fpr: float
    fnr: float
    precision: float
    brier: float
    positive_rate: float


def _safe_rate(numerator: float, denominator: float) -> float:
    if denominator:
        return float(numerator / denominator)
    return float("nan")


def group_error_rates(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: np.ndarray,
    min_group_size: int = 100,
) -> pd.DataFrame:
    rows = []
    for code in sorted(np.unique(groups)):
        mask = groups == code
        if mask.sum() < min_group_size:
            continue

        y_g = y_true[mask]
        y_hat = y_pred[mask]
        tn, fp, fn, tp = confusion_matrix(y_g, y_hat, labels=[0, 1]).ravel()

        rows.append(
            GroupMetrics(
                race_code=int(code),
                race=race_label(code),
                n=int(mask.sum()),
                accuracy=accuracy_score(y_g, y_hat),
                tpr=_safe_rate(tp, tp + fn),
                fpr=_safe_rate(fp, fp + tn),
                fnr=_safe_rate(fn, fn + tp),
                precision=_safe_rate(tp, tp + fp),
                brier=brier_score_loss(y_g, y_hat),
                positive_rate=float(y_hat.mean()),
            )
        )

    return pd.DataFrame([row.__dict__ for row in rows])


def group_probabilistic_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    groups: np.ndarray,
    min_group_size: int = 100,
) -> pd.DataFrame:
    rows = []
    for code in sorted(np.unique(groups)):
        mask = groups == code
        if mask.sum() < min_group_size:
            continue

        y_g = y_true[mask]
        p_g = y_prob[mask]
        auc = (
            roc_auc_score(y_g, p_g)
            if len(np.unique(y_g)) > 1
            else float("nan")
        )

        rows.append(
            {
                "race_code": int(code),
                "race": race_label(code),
                "n": int(mask.sum()),
                "brier": brier_score_loss(y_g, p_g),
                "auc": auc,
                "mean_predicted_prob": float(p_g.mean()),
                "base_rate": float(y_g.mean()),
            }
        )

    return pd.DataFrame(rows)


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)

    for low, high in zip(bins[:-1], bins[1:]):
        if high == 1.0:
            mask = (y_prob >= low) & (y_prob <= high)
        else:
            mask = (y_prob >= low) & (y_prob < high)

        if not mask.any():
            continue

        bin_acc = y_true[mask].mean()
        bin_conf = y_prob[mask].mean()
        ece += mask.sum() / n * abs(bin_acc - bin_conf)

    return float(ece)


def calibration_by_group(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    groups: np.ndarray,
    n_bins: int = 10,
    min_group_size: int = 100,
) -> pd.DataFrame:
    rows = []
    for code in sorted(np.unique(groups)):
        mask = groups == code
        if mask.sum() < min_group_size:
            continue

        y_g = y_true[mask]
        p_g = y_prob[mask]
        rows.append(
            {
                "race_code": int(code),
                "race": race_label(code),
                "n": int(mask.sum()),
                "ece": expected_calibration_error(y_g, p_g, n_bins=n_bins),
                "mean_predicted_prob": float(p_g.mean()),
                "base_rate": float(y_g.mean()),
            }
        )

    return pd.DataFrame(rows)


def calibration_bins(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> pd.DataFrame:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []

    for idx, (low, high) in enumerate(zip(bins[:-1], bins[1:])):
        if high == 1.0:
            mask = (y_prob >= low) & (y_prob <= high)
        else:
            mask = (y_prob >= low) & (y_prob < high)

        rows.append(
            {
                "bin": idx,
                "bin_low": low,
                "bin_high": high,
                "count": int(mask.sum()),
                "mean_predicted": float(y_prob[mask].mean()) if mask.any() else np.nan,
                "fraction_positive": float(y_true[mask].mean()) if mask.any() else np.nan,
            }
        )

    return pd.DataFrame(rows)


def threshold_sweep(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    groups: np.ndarray,
    thresholds: np.ndarray | None = None,
    min_group_size: int = 100,
) -> pd.DataFrame:
    if thresholds is None:
        thresholds = np.linspace(0.05, 0.95, 19)

    rows = []
    for threshold in thresholds:
        y_pred = (y_prob >= threshold).astype(int)
        for code in sorted(np.unique(groups)):
            mask = groups == code
            if mask.sum() < min_group_size:
                continue

            y_g = y_true[mask]
            y_hat = y_pred[mask]
            tn, fp, fn, tp = confusion_matrix(y_g, y_hat, labels=[0, 1]).ravel()

            rows.append(
                {
                    "threshold": float(threshold),
                    "race_code": int(code),
                    "race": race_label(code),
                    "tpr": _safe_rate(tp, tp + fn),
                    "fpr": _safe_rate(fp, fp + tn),
                    "positive_rate": float(y_hat.mean()),
                    "accuracy": accuracy_score(y_g, y_hat),
                }
            )

    return pd.DataFrame(rows)


def disparity_summary(metrics: pd.DataFrame, metric: str) -> dict[str, float]:
    values = metrics[metric].dropna()
    if values.empty:
        return {
            "max_min_gap": float("nan"),
            "std": float("nan"),
            "mean": float("nan"),
        }

    return {
        "max_min_gap": float(values.max() - values.min()),
        "std": float(values.std()),
        "mean": float(values.mean()),
    }
