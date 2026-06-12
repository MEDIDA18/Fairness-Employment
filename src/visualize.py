"""Visualisations for fairness analysis."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", context="talk")


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_group_error_rates(
    metrics: pd.DataFrame,
    model_name: str,
    state: str,
    output_dir: Path,
) -> None:
    plot_df = metrics.melt(
        id_vars=["race"],
        value_vars=["tpr", "fpr", "fnr"],
        var_name="metric",
        value_name="rate",
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=plot_df, x="race", y="rate", hue="metric", ax=ax)
    ax.set_title(f"{model_name} – error rates by race ({state})")
    ax.set_xlabel("Race group (RAC1P)")
    ax.set_ylabel("Rate")
    ax.tick_params(axis="x", rotation=30)
    _save(fig, output_dir / f"{state}_{model_name}_error_rates.png")


def plot_calibration(
    bins: pd.DataFrame,
    group_bins: dict[str, pd.DataFrame] | None,
    model_name: str,
    state: str,
    output_dir: Path,
) -> None:
    n_panels = 1 + (len(group_bins) if group_bins else 0)
    ncols = min(n_panels, 4)
    fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 5))
    if ncols == 1:
        axes = [axes]
    else:
        axes = list(axes)

    def _draw(ax, df: pd.DataFrame, title: str) -> None:
        valid = df.dropna(subset=["mean_predicted", "fraction_positive"])
        ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfect calibration")
        ax.scatter(
            valid["mean_predicted"],
            valid["fraction_positive"],
            s=valid["count"] / valid["count"].max() * 200 + 20,
            alpha=0.8,
        )
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Observed employment rate")
        ax.set_title(title)

    _draw(axes[0], bins, f"Overall ({state})")

    if group_bins:
        for ax, (race, df) in zip(axes[1:], list(group_bins.items())[:3]):
            _draw(ax, df, race)

    fig.suptitle(f"{model_name} – calibration")
    _save(fig, output_dir / f"{state}_{model_name}_calibration.png")


def plot_threshold_behaviour(
    sweep: pd.DataFrame,
    model_name: str,
    state: str,
    output_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for race in sweep["race"].unique():
        subset = sweep[sweep["race"] == race]
        axes[0].plot(
            subset["threshold"],
            subset["tpr"],
            marker="o",
            label=race,
        )
        axes[1].plot(
            subset["threshold"],
            subset["positive_rate"],
            marker="o",
            label=race,
        )

    axes[0].set_title("True positive rate vs threshold")
    axes[0].set_xlabel("Threshold")
    axes[0].set_ylabel("TPR")
    axes[0].legend(fontsize=9)

    axes[1].set_title("Positive prediction rate vs threshold")
    axes[1].set_xlabel("Threshold")
    axes[1].set_ylabel("P(employed)")
    axes[1].legend(fontsize=9)

    fig.suptitle(f"{model_name} – threshold behaviour ({state})")
    _save(fig, output_dir / f"{state}_{model_name}_thresholds.png")


def plot_state_comparison(
    summary: pd.DataFrame,
    metric: str,
    model_name: str,
    output_dir: Path,
) -> None:
    top_groups = (
        summary.groupby("race")["n"].sum().nlargest(4).index
    )
    plot_df = summary[summary["race"].isin(top_groups)]

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(data=plot_df, x="state", y=metric, hue="race", ax=ax)
    ax.set_title(f"{model_name} – {metric.upper()} by state and race")
    ax.tick_params(axis="x", rotation=20)
    _save(fig, output_dir / f"multi_state_{model_name}_{metric}.png")


def plot_coefficients(
    coefs: pd.DataFrame,
    state: str,
    output_dir: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 7))
    colors = ["#c0392b" if c < 0 else "#2980b9" for c in coefs["coefficient"]]
    ax.barh(coefs["feature"], coefs["coefficient"], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title(f"Logistic regression coefficients ({state})")
    ax.set_xlabel("Standardised coefficient")
    _save(fig, output_dir / f"{state}_logistic_coefficients.png")
