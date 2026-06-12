# Project 15: Fairness in Employment Outcome Modelling with ACS Microdata

This project trains **interpretable** (logistic regression) and **boosted** (XGBoost) models on the Folktables [ACSEmployment](https://github.com/socialfoundations/folktables) task, then compares **error rates**, **calibration**, and **threshold behaviour** across race groups and U.S. states.

## Problem

Employment outcome models can encode structural disparities present in survey data. We therefore report group-level metrics rather than treating aggregate accuracy as sufficient, and we compare how model behaviour shifts across states with different labour-market contexts.

## Dataset

- **Source:** American Community Survey (ACS) PUMS via [folktables](https://github.com/socialfoundations/folktables)
- **Task:** `ACSEmployment` — predict whether an individual aged 16–90 is employed (`ESR == 1`)
- **Sensitive group:** `RAC1P` (race)
- **Features:** age, education, marital status, disability indicators, sex, and related ACS person-level fields

Data are downloaded automatically on first use into `data/`.

## Setup

```bash
cd project-15-fairness-employment-acs
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

## Run

```bash
python run.py
```

Defaults train both models on Alabama, Texas, and California with a 5% ACS subsample (`density=0.05`) for faster iteration.

```bash
python run.py --states AL TX CA NY --models logistic xgboost --density 0.1
```

### Outputs

| Location | Contents |
|----------|----------|
| `outputs/tables/` | Per-state/model CSVs: error rates, calibration, threshold sweeps, disparity summaries |
| `outputs/figures/` | Bar charts, calibration curves, threshold plots, multi-state comparisons |

## Metrics

- **Error rates:** accuracy, TPR, FPR, FNR, precision, positive prediction rate
- **Calibration:** expected calibration error (ECE) and reliability-style bin plots
- **Threshold behaviour:** TPR and positive rate vs decision threshold (0.05–0.95)
- **Disparity summary:** max–min gap, mean, and standard deviation of group metrics

Groups with fewer than 100 test observations are excluded from fairness reporting to avoid unstable estimates.

## Interpretation notes

- Differences across race groups may reflect **historical inequity** in labour markets, not necessarily causal effects of individual attributes.
- Models trained on ACS microdata describe associations in survey data; they should **not** be deployed for high-stakes decisions without domain review, stakeholder input, and additional validation.
- State comparisons highlight **environmental shift** — the same model can show different fairness profiles in different regions.

## Project structure

```
project-15-fairness-employment-acs/
├── run.py              # End-to-end pipeline
├── src/
│   ├── data.py         # Folktables loading and splits
│   ├── models.py       # Logistic regression and XGBoost
│   ├── fairness.py     # Group metrics and calibration
│   └── visualize.py    # Figures
├── data/               # Downloaded ACS files (created at runtime)
└── outputs/
    ├── tables/
    └── figures/
```

## References

- Ding et al., *Retiring Adult: New Datasets for Fair Machine Learning*, NeurIPS 2021 — [folktables GitHub](https://github.com/socialfoundations/folktables)
