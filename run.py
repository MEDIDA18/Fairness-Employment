"""Run fairness analysis for ACSEmployment models across states."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.data import FEATURE_NAMES, load_multiple_states, race_label, summarize_groups
from src.fairness import (
    calibration_bins,
    calibration_by_group,
    disparity_summary,
    group_error_rates,
    group_probabilistic_metrics,
    threshold_sweep,
)
from src.models import (
    evaluate_model,
    logistic_coefficients,
    train_logistic_regression,
    train_xgboost,
)
from src.visualize import (
    plot_calibration,
    plot_coefficients,
    plot_group_error_rates,
    plot_state_comparison,
    plot_threshold_behaviour,
)

DEFAULT_STATES = ["AL", "TX", "CA"]
TRAINERS = {
    "logistic": train_logistic_regression,
    "xgboost": train_xgboost,
}


def build_group_calibration_bins(
    y_true,
    y_prob,
    groups,
    min_group_size: int = 100,
    n_bins: int = 10,
) -> dict[str, pd.DataFrame]:
    group_bins: dict[str, pd.DataFrame] = {}
    for code in sorted(set(groups)):
        mask = groups == code
        if mask.sum() < min_group_size:
            continue
        race = race_label(code)
        group_bins[race] = calibration_bins(y_true[mask], y_prob[mask], n_bins=n_bins)
    return group_bins


def analyze_state(
    dataset,
    model_name: str,
    train_fn,
    tables_dir: Path,
    figures_dir: Path,
    min_group_size: int = 100,
    random_state: int = 42,
) -> pd.DataFrame:
    state = dataset.state
    model = train_fn(dataset.X_train, dataset.y_train, random_state=random_state)
    result = evaluate_model(model_name, model, dataset.X_test)

    error_rates = group_error_rates(
        dataset.y_test,
        result.y_pred,
        dataset.group_test,
        min_group_size=min_group_size,
    )
    prob_metrics = group_probabilistic_metrics(
        dataset.y_test,
        result.y_prob,
        dataset.group_test,
        min_group_size=min_group_size,
    )
    calibration = calibration_by_group(
        dataset.y_test,
        result.y_prob,
        dataset.group_test,
        min_group_size=min_group_size,
    )
    sweep = threshold_sweep(
        dataset.y_test,
        result.y_prob,
        dataset.group_test,
        min_group_size=min_group_size,
    )
    overall_bins = calibration_bins(dataset.y_test, result.y_prob)

    prefix = f"{state}_{model_name}"
    error_rates.to_csv(tables_dir / f"{prefix}_error_rates.csv", index=False)
    prob_metrics.to_csv(tables_dir / f"{prefix}_probabilistic_metrics.csv", index=False)
    calibration.to_csv(tables_dir / f"{prefix}_calibration.csv", index=False)
    sweep.to_csv(tables_dir / f"{prefix}_threshold_sweep.csv", index=False)
    overall_bins.to_csv(tables_dir / f"{prefix}_calibration_bins.csv", index=False)

    if not error_rates.empty:
        plot_group_error_rates(error_rates, model_name, state, figures_dir)
    if not sweep.empty:
        plot_threshold_behaviour(sweep, model_name, state, figures_dir)

    group_bins = build_group_calibration_bins(
        dataset.y_test,
        result.y_prob,
        dataset.group_test,
        min_group_size=min_group_size,
    )
    plot_calibration(overall_bins, group_bins, model_name, state, figures_dir)

    if model_name == "logistic":
        coefs = logistic_coefficients(model, FEATURE_NAMES)
        coefs.to_csv(tables_dir / f"{state}_logistic_coefficients.csv", index=False)
        plot_coefficients(coefs, state, figures_dir)

    summary_rows = []
    for _, row in error_rates.iterrows():
        summary_rows.append(
            {
                "state": state,
                "model": model_name,
                "race_code": row["race_code"],
                "race": row["race"],
                "n": row["n"],
                "accuracy": row["accuracy"],
                "tpr": row["tpr"],
                "fpr": row["fpr"],
                "fnr": row["fnr"],
                "precision": row["precision"],
                "brier": row["brier"],
                "positive_rate": row["positive_rate"],
            }
        )

    for _, row in calibration.iterrows():
        for summary_row in summary_rows:
            if summary_row["race_code"] == row["race_code"]:
                summary_row["ece"] = row["ece"]
                summary_row["base_rate"] = row["base_rate"]

    disparity_rows = []
    for metric in ["tpr", "fpr", "fnr", "ece"]:
        if metric in error_rates.columns or metric == "ece":
            source = calibration if metric == "ece" else error_rates
            if metric in source.columns:
                stats = disparity_summary(source, metric)
                disparity_rows.append(
                    {
                        "state": state,
                        "model": model_name,
                        "metric": metric,
                        **stats,
                    }
                )

    pd.DataFrame(disparity_rows).to_csv(
        tables_dir / f"{prefix}_disparity_summary.csv",
        index=False,
    )

    return pd.DataFrame(summary_rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fairness in employment outcome modelling with ACS microdata.",
    )
    parser.add_argument(
        "--states",
        nargs="+",
        default=DEFAULT_STATES,
        help="Two-letter state codes (default: AL TX CA).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(TRAINERS),
        default=list(TRAINERS),
        help="Models to train.",
    )
    parser.add_argument(
        "--density",
        type=float,
        default=0.05,
        help="ACS subsampling density passed to folktables.",
    )
    parser.add_argument(
        "--min-group-size",
        type=int,
        default=100,
        help="Minimum test-set group size for fairness reporting.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Do not attempt to download ACS files.",
    )
    args = parser.parse_args()

    tables_dir = Path("outputs/tables")
    figures_dir = Path("outputs/figures")
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    datasets = load_multiple_states(
        args.states,
        density=args.density,
        random_state=args.random_state,
        download=not args.no_download,
    )

    group_summaries = []
    for state, dataset in datasets.items():
        group_summary = summarize_groups(dataset.group_test, dataset.y_test)
        group_summary["state"] = state
        group_summaries.append(group_summary)

    pd.concat(group_summaries, ignore_index=True).to_csv(
        tables_dir / "group_summary.csv",
        index=False,
    )

    all_results = []
    for state, dataset in datasets.items():
        for model_name in args.models:
            print(f"Training {model_name} on {state}...")
            summary = analyze_state(
                dataset,
                model_name,
                TRAINERS[model_name],
                tables_dir,
                figures_dir,
                min_group_size=args.min_group_size,
                random_state=args.random_state,
            )
            if not summary.empty:
                all_results.append(summary)

    if not all_results:
        print("No groups met the minimum size threshold.")
        return

    combined = pd.concat(all_results, ignore_index=True)
    combined.to_csv(tables_dir / "combined_fairness_summary.csv", index=False)

    for model_name in args.models:
        model_df = combined[combined["model"] == model_name]
        if model_df.empty:
            continue
        for metric in ["tpr", "fpr", "ece"]:
            if metric in model_df.columns:
                plot_state_comparison(model_df, metric, model_name, figures_dir)

    print(f"Finished. Tables: {tables_dir.resolve()}")
    print(f"Figures: {figures_dir.resolve()}")


if __name__ == "__main__":
    main()
