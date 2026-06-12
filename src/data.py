"""Load and prepare Folktables ACSEmployment data."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from folktables import ACSEmployment, ACSDataSource
from sklearn.model_selection import train_test_split

RACE_LABELS: dict[int, str] = {
    1: "White",
    2: "Black",
    3: "American Indian",
    4: "Alaska Native",
    5: "Pacific Islander",
    6: "Asian",
    7: "Other",
    8: "Two or More Races",
}

FEATURE_NAMES = list(ACSEmployment.features)


@dataclass
class StateDataset:
    state: str
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    group_train: np.ndarray
    group_test: np.ndarray


def load_state_data(
    state: str,
    survey_year: str = "2018",
    density: float = 0.05,
    test_size: float = 0.2,
    random_state: int = 42,
    download: bool = True,
) -> StateDataset:
    """Load ACSEmployment data for a single state and split train/test."""
    data_source = ACSDataSource(
        survey_year=survey_year,
        horizon="1-Year",
        survey="person",
        root_dir="data",
    )
    acs_data = data_source.get_data(
        states=[state],
        density=density,
        random_seed=random_state,
        download=download,
    )
    features, label, group = ACSEmployment.df_to_numpy(acs_data)

    X_train, X_test, y_train, y_test, group_train, group_test = train_test_split(
        features,
        label,
        group,
        test_size=test_size,
        random_state=random_state,
        stratify=label,
    )

    return StateDataset(
        state=state,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        group_train=group_train,
        group_test=group_test,
    )


def load_multiple_states(states: Iterable[str], **kwargs) -> dict[str, StateDataset]:
    """Load ACSEmployment data for multiple states."""
    return {state: load_state_data(state, **kwargs) for state in states}


def race_label(code: float | int) -> str:
    return RACE_LABELS.get(int(code), f"Code {int(code)}")


def summarize_groups(groups: np.ndarray, labels: np.ndarray) -> pd.DataFrame:
    """Summarize employment rate by race group in a sample."""
    rows = []
    for code in sorted(np.unique(groups)):
        mask = groups == code
        rows.append(
            {
                "race_code": int(code),
                "race": race_label(code),
                "n": int(mask.sum()),
                "employment_rate": float(labels[mask].mean()),
            }
        )
    return pd.DataFrame(rows)
