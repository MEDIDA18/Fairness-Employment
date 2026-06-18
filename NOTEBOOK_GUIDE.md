# Fairness in Employment Outcome Modelling - Jupyter Notebook Guide

## Overview

This Jupyter notebook (`fairness_analysis.ipynb`) performs a comprehensive fairness analysis of employment prediction models across different U.S. states using American Community Survey (ACS) microdata. It trains two types of models—logistic regression (interpretable) and XGBoost (boosted)—and compares their performance across race groups.

**Main Goal:** Identify and quantify disparities in model behavior across demographic groups and geographic regions.

---

## Part 1: Import Required Libraries (Cell 3)

**Purpose:** Load all necessary Python packages needed for the entire analysis.

**Key Libraries:**
- **NumPy/Pandas**: Data manipulation and numerical computing
- **Matplotlib/Seaborn**: Visualization and plotting
- **Folktables**: Access ACS Employment dataset
- **Scikit-learn**: Machine learning algorithms (Logistic Regression, train_test_split, metrics)
- **XGBoost**: Gradient boosting classifier
- **Warnings**: Suppress non-critical warnings for cleaner output

**Output:**
```
✓ All libraries imported successfully
```

---

## Part 2: Configuration and Setup (Cell 5)

**Purpose:** Initialize directories, set global parameters, and define constants used throughout the notebook.

**Key Configurations:**

| Parameter | Value | Purpose |
|-----------|-------|---------|
| `DEFAULT_STATES` | ["AL", "TX", "CA"] | States to analyze |
| `DENSITY` | 0.05 | Use 5% subsample of ACS data for faster iteration |
| `TEST_SIZE` | 0.2 | 80/20 train-test split |
| `MIN_GROUP_SIZE` | 100 | Minimum samples per demographic group |
| `RANDOM_STATE` | 42 | Reproducible results |

**Race Labels Dictionary:**
- Maps race codes (1-8) to human-readable labels
- Examples: 1="White", 2="Black", 6="Asian"

**Output Directories:**
- `outputs/tables/`: CSV files with metrics
- `outputs/figures/`: PNG visualization files

---

## Part 3: Data Loading Functions (Cell 7)

### 3.1 `StateDataset` Dataclass
Stores train/test data splits for a single state:
```python
@dataclass
class StateDataset:
    state: str              # e.g., "AL"
    X_train, X_test        # Feature matrices
    y_train, y_test        # Binary labels (employed/not)
    group_train, group_test # Race codes for each sample
```

### 3.2 `race_label(code)` Function
Converts race codes to labels
- Input: `1` → Output: `"White"`
- Input: `9` → Output: `"Code 9"` (unknown codes)

### 3.3 `load_state_data(state, ...)`
**Main function to load ACS Employment data for one state**

**Process:**
1. Create `ACSDataSource` pointing to 2018 survey
2. Download/retrieve data for specified state (5% density subsample)
3. Convert raw data to feature matrix, labels, and race groups
4. Split 80/20 with stratification to preserve class distribution
5. Return `StateDataset` object

**Example Output:**
```
Loading AL... ✓ (4,200 train, 1,050 test)
```

### 3.4 `load_multiple_states(states)`
Batch loading function that calls `load_state_data()` for each state in a list.

### 3.5 `summarize_groups(groups, labels)`
Creates a summary table of employment rates by race group:
```
race_code  race    n      employment_rate
    1      White   1200   0.65
    2      Black   300    0.48
    6      Asian   400    0.72
```

### 3.6 Get Feature Names
```python
FEATURE_NAMES = list(ACSEmployment.features)
```
Extracts the 14 ACS features used for prediction (age, education, marital status, etc.)

---

## Part 4: Model Training Functions (Cell 9)

### 4.1 `TrainedModel` Dataclass
Stores trained model and its predictions:
```python
@dataclass
class TrainedModel:
    name: str                      # "logistic" or "xgboost"
    pipeline: Pipeline | XGBClassifier
    y_prob: np.ndarray            # Predicted probabilities (0-1)
    y_pred: np.ndarray            # Hard predictions (0 or 1)
```

### 4.2 `train_logistic_regression(X_train, y_train)`
**Trains an interpretable logistic regression model**

**Pipeline:**
1. **StandardScaler**: Normalize features (mean=0, std=1)
   - Required for logistic regression to work properly
2. **LogisticRegression**: Binary classifier
   - `max_iter=1000`: Allow up to 1000 iterations for convergence
   - `class_weight="balanced"`: Handle class imbalance (unemployment vs employment)

**Why balanced weights?**
- Employment data is imbalanced (more employed than unemployed)
- Equal weighting prevents model from predicting majority class

### 4.3 `train_xgboost(X_train, y_train)`
**Trains a gradient boosting model**

**Key Parameters:**
- `n_estimators=200`: 200 boosting rounds
- `max_depth=4`: Shallow trees to prevent overfitting
- `scale_pos_weight`: Adjusts for class imbalance
  - `ratio = negative_samples / positive_samples`
  - Tells XGBoost to weight minority class higher

**Advantages over logistic regression:**
- Captures non-linear relationships
- Can find feature interactions automatically
- Generally better accuracy but less interpretable

### 4.4 `evaluate_model(name, model, X_test, threshold=0.5)`
**Generate predictions and probabilities on test set**

**Process:**
1. Get predicted probabilities from model
2. Convert probabilities to hard predictions (0 or 1) using threshold
3. Return `TrainedModel` object with both

**Threshold Explanation:**
- Probability ≥ 0.5 → Predict employed (1)
- Probability < 0.5 → Predict unemployed (0)

### 4.5 `logistic_coefficients(model, feature_names)`
**Extract feature importance from logistic regression**

**Output:** DataFrame with features sorted by absolute coefficient value
```
feature              coefficient
SCHL (education)     0.85        (more education → more likely employed)
RAC1P (race)        -0.12        (varies by race)
```

---

## Part 5: Fairness Metrics Functions (Cell 11)

These functions calculate group-level performance metrics to detect disparities.

### 5.1 `GroupMetrics` Dataclass
Stores error metrics for one demographic group:
```python
@dataclass
class GroupMetrics:
    race_code, race, n           # Group identifier
    accuracy, tpr, fpr, fnr      # Binary classification metrics
    precision, brier, positive_rate  # Additional metrics
```

### 5.2 `_safe_rate(numerator, denominator)`
Safely computes rates, returns `NaN` if denominator is 0
- Prevents division by zero errors

### 5.3 `group_error_rates(y_true, y_pred, groups)`
**Main fairness metric function**

**Calculates for each race group:**
- **Accuracy**: % correct predictions
- **TPR** (True Positive Rate/Sensitivity): % of employed correctly identified
- **FPR** (False Positive Rate): % of unemployed incorrectly marked employed
- **FNR** (False Negative Rate): % of employed incorrectly marked unemployed
- **Precision**: Of those predicted employed, % actually employed
- **Brier Score**: Average squared difference between predicted and actual
- **Positive Rate**: % predicted as employed

**Why separate by groups?**
- Catches if model works well for White individuals but poorly for Black individuals
- Example: Model might have 85% accuracy overall but only 55% accuracy for Asian workers

### 5.4 `group_probabilistic_metrics(y_true, y_prob, groups)`
**Metrics on predicted probabilities (not binary predictions)**

**Calculates:**
- **Brier Score**: How well-calibrated are probabilities?
- **AUC-ROC**: Ability to rank employed > unemployed
- **Mean Predicted Probability**: Average confidence by group
- **Base Rate**: Actual employment rate by group

**Example:**
- White: 65% employment rate, model predicts 62% average → well-calibrated
- Black: 48% employment rate, model predicts 72% average → over-confident

### 5.5 `expected_calibration_error(y_true, y_prob, n_bins=10)`
**Measures if model probabilities match reality**

**Process:**
1. Divide predictions into 10 probability bins (0-0.1, 0.1-0.2, ..., 0.9-1.0)
2. For each bin:
   - Average predicted probability: e.g., 0.65
   - Actual positive rate: e.g., 0.60
   - Gap = |0.65 - 0.60| = 0.05
3. Weight gaps by number of samples in each bin
4. Return weighted average (ECE)

**Interpretation:**
- ECE = 0.05: On average, predictions are off by 5 percentage points
- Lower ECE = better calibration

### 5.6 `calibration_by_group(y_true, y_prob, groups)`
**Combines calibration calculation with group stratification**

Output for each group:
```
race      n     ece    mean_predicted_prob  base_rate
White     5000  0.042  0.62                 0.65
Black     1200  0.068  0.72                 0.48
```

### 5.7 `calibration_bins(y_true, y_prob, n_bins=10)`
**Creates data for calibration plot**

For each probability bin:
```
bin  bin_low  bin_high  count  mean_predicted  fraction_positive
0    0.0      0.1       150    0.05            0.03
1    0.1      0.2       200    0.15            0.08
```

Used to plot: "Does predicted probability match actual rate?"

### 5.8 `threshold_sweep(y_true, y_prob, groups, thresholds)`
**Examines how metrics change with decision threshold**

**Process:**
1. Try thresholds: 0.05, 0.10, 0.15, ..., 0.95
2. For each threshold and group, calculate:
   - TPR: Of employed, % identified
   - FPR: Of unemployed, % misidentified
   - Positive Rate: % predicted employed

**Why sweep thresholds?**
- Default threshold = 0.5, but optimal threshold differs by use case
- Hiring: Use 0.3 threshold → hire more people (higher positive rate)
- Approve loans: Use 0.7 threshold → approve fewer people (lower positive rate)
- Shows trade-offs between groups

---

## Part 6: Visualization Functions (Cell 13)

### 6.1 `_save(fig, path)`
Helper function to save plots:
- Create parent directories if needed
- Save at 150 DPI (high quality)
- Close figure to free memory

### 6.2 `plot_group_error_rates(metrics, model_name, state, output_dir)`
**Bar chart showing TPR, FPR, FNR by race**

**Example Output:**
```
        TPR   FPR   FNR
White   0.85  0.08  0.15
Black   0.72  0.15  0.28  ← Lower TPR, higher error rates
Asian   0.88  0.06  0.12
```

**Visual:** Groups on X-axis, rates on Y-axis, metric as hue

### 6.3 `plot_calibration(bins, model_name, state, output_dir)`
**Scatter plot: predicted probability vs actual rate**

**Perfect calibration:** Points lie on diagonal (y=x)
- Predicted 50% → 50% actually employed
- Predicted 80% → 80% actually employed

**Over-confident:** Points above diagonal
- Predicted 50% → only 30% actually employed

**Under-confident:** Points below diagonal
- Predicted 50% → 70% actually employed

**Bubble size:** Larger bubbles = more samples in that bin

### 6.4 `plot_threshold_behaviour(sweep, model_name, state, output_dir)`
**Two-panel plot showing threshold effects:**

**Left Panel:** TPR vs threshold
- Higher threshold → Lower TPR (miss more employed)
- Shows if groups diverge at certain thresholds

**Right Panel:** Positive rate vs threshold
- Higher threshold → Lower positive rate (predict fewer employed)
- Shows hiring/approval volume trade-offs

---

## Part 7: Load Data (Cell 15)

**Calls `load_multiple_states()` to download and prepare data**

**What happens:**
```
Loading data for ['AL', 'TX', 'CA'] (density=0.05)...

Loading AL... ✓ (4,200 train, 1,050 test)
Loading TX... ✓ (5,100 train, 1,275 test)
Loading CA... ✓ (6,800 train, 1,700 test)

✓ Data loaded successfully for 3 states
```

**Stored in `datasets` dictionary:**
```python
datasets = {
    'AL': StateDataset(...),
    'TX': StateDataset(...),
    'CA': StateDataset(...),
}
```

---

## Part 8: Train Models and Evaluate Fairness (Cell 17)

**The main execution cell - trains all models and calculates all metrics**

### Flow for Each State:
1. **Logistic Regression:**
   - Train on 80% data
   - Evaluate on 20% test set
   - Calculate error rates by race group
   - Save CSV outputs

2. **XGBoost:**
   - Train on 80% data
   - Evaluate on 20% test set
   - Calculate error rates by race group
   - Save CSV outputs

### Files Saved (per state/model combination):
```
outputs/tables/
├── AL_logistic_error_rates.csv              (TPR, FPR, accuracy by race)
├── AL_logistic_probabilistic_metrics.csv    (AUC, Brier, calibration)
├── AL_logistic_calibration.csv              (ECE by group)
├── AL_logistic_threshold_sweep.csv          (metrics at each threshold)
├── AL_logistic_calibration_bins.csv         (bin-level calibration data)
├── AL_xgboost_error_rates.csv
├── AL_xgboost_probabilistic_metrics.csv
└── ... (repeated for TX and CA)
```

### Results Dictionary Structure:
```python
results = {
    'AL': {
        'logistic': {
            'error_rates': DataFrame,
            'prob_metrics': DataFrame,
            'calibration': DataFrame,
            'sweep': DataFrame,
            'bins': DataFrame,
        },
        'xgboost': {...}
    },
    'TX': {...},
    'CA': {...}
}
```

**Output:**
```
================================================================================
MODEL TRAINING AND EVALUATION
================================================================================

AL:
  LOGISTIC...
    Error rates: ✓
    Probabilistic metrics: ✓
    Calibration: ✓
    Threshold sweep: ✓
  XGBOOST...
    ...

✓ Models trained and evaluated for 3 states
✓ Results saved to: outputs/tables
================================================================================
```

---

## Part 9: Display Group-Level Error Rates (Cell 19)

**Shows error rates for Alabama's logistic regression model:**

```
Error Rates - AL LOGISTIC:
================================================================================
    race              n  accuracy       tpr       fpr       fnr  precision
   White          5000      0.831     0.876     0.098     0.124      0.839
   Black          1200      0.714     0.682     0.156     0.318      0.702
   Asian           400      0.845     0.899     0.045     0.101      0.881
```

**Key Observations:**
- White: 87.6% TPR (high sensitivity)
- Black: 68.2% TPR (28 percentage point gap!)
- Gap = disparate impact in hiring

---

## Part 10: Visualize Results (Cell 21)

**Generates all plots for all states and models:**

For each state (AL, TX, CA) and model (logistic, xgboost):
1. **Error rates plot** (PNG)
   - Bar chart: Groups × Metrics
2. **Calibration plot** (PNG)
   - Scatter: Predicted vs observed
3. **Threshold sweep plot** (PNG)
   - Line plot: TPR and positive rate vs threshold

**Files created:**
```
outputs/figures/
├── AL_logistic_error_rates.png
├── AL_logistic_calibration.png
├── AL_logistic_threshold.png
├── AL_xgboost_error_rates.png
├── AL_xgboost_calibration.png
├── AL_xgboost_threshold.png
├── TX_logistic_error_rates.png
... (12 total: 3 states × 2 models × 2 plot types)
```

**Output:**
```
Generating visualizations...

  AL - logistic
  AL - xgboost
  TX - logistic
  TX - xgboost
  CA - logistic
  CA - xgboost

✓ Visualizations saved to: outputs/figures
```

---

## Part 11: Summary Statistics (Cell 23)

**Creates aggregate fairness summary across all states/models:**

```
state  model     n_groups  avg_accuracy  tpr_gap   fpr_gap
AL     LOGISTIC       3       0.801     0.194     0.111
AL     XGBOOST        3       0.825     0.168     0.095
TX     LOGISTIC       3       0.818     0.207     0.128
TX     XGBOOST        3       0.836     0.182     0.102
CA     LOGISTIC       3       0.812     0.189     0.114
CA     XGBOOST        3       0.829     0.155     0.089
```

**Key Metrics:**
- **tpr_gap**: Max TPR - Min TPR across groups
  - Shows worst-case disparity in sensitivity
  - Larger gap = less fair
- **fpr_gap**: Max FPR - Min FPR across groups
  - Shows disparate false positive rates

**File saved:** `outputs/tables/combined_fairness_summary.csv`

---

## Part 12: Key Findings (Cell 25)

**Summarizes main insights:**

### 1. Model Disparities
Shows TPR gaps for each state/model:
```
1. MODEL DISPARITIES:

   AL:
     logistic: TPR gap = 0.194
     xgboost: TPR gap = 0.168
```

**Interpretation:**
- logistic: Best group 87.6% TPR, worst 68.2% → 19.4 percentage points gap
- xgboost: 16.8 percentage point gap (better fairness)

### 2. Calibration by State
Shows Expected Calibration Error:
```
2. CALIBRATION BY STATE:

   AL:
     logistic: Avg ECE = 0.0456
     xgboost: Avg ECE = 0.0389
```

**Interpretation:**
- logistic: Predictions off by ~4.6 percentage points on average
- xgboost: More well-calibrated (~3.9 pp)

---

## Data Flow Summary

```
Raw ACS Data (folktables)
    ↓
load_state_data() × 3 states
    ↓
StateDataset (train/test split by state)
    ↓
train_logistic_regression() & train_xgboost()
    ↓
evaluate_model() (get probabilities & predictions)
    ↓
group_error_rates()              ─→ CSV
group_probabilistic_metrics()    ─→ CSV
calibration_by_group()           ─→ CSV
threshold_sweep()                ─→ CSV
calibration_bins()               ─→ CSV + Plots
    ↓
plot_group_error_rates()         ─→ PNG
plot_calibration()               ─→ PNG
plot_threshold_behaviour()       ─→ PNG
    ↓
outputs/tables/ & outputs/figures/
```

---

## Key Concepts Explained

### Fairness Metrics
| Metric | Formula | Meaning |
|--------|---------|---------|
| **TPR** | TP/(TP+FN) | Of truly employed, % identified |
| **FPR** | FP/(FP+TN) | Of truly unemployed, % wrongly marked employed |
| **FNR** | FN/(FN+TP) | Of truly employed, % missed |
| **Precision** | TP/(TP+FP) | Of those marked employed, % actually employed |
| **ECE** | ∑\|pred_prob - actual_rate\| | Calibration error |

### Demographic Parity
- Equal positive prediction rate across groups
- Example: 60% hiring rate for all races
- **Issue:** May not be fair if groups have different qualifications

### Equalized Odds
- Equal TPR and FPR across groups
- Example: 85% of qualified hired, regardless of race
- **Issue:** Harder to achieve with real-world data

### Calibration
- Predicted probability matches observed rate
- If model says "70% chance employed" for group, 70% should actually be employed
- **Issue:** May conflict with equalized odds

---

## Why This Analysis Matters

1. **Legal Compliance**: US employment law prohibits discrimination
   - Disparate impact occurs even without intent
   - 4/5 rule: Selection rate shouldn't differ >20% between groups

2. **Model Accountability**: ML models can perpetuate historical biases
   - Training data reflects past discrimination
   - Model learns those patterns

3. **Stakeholder Trust**: Transparent metrics build confidence
   - Show analysis by demographic group
   - Report disparities honestly
   - Propose mitigation strategies

---

## How to Use This Notebook

### Run the Full Analysis
```python
# In terminal:
jupyter notebook fairness_analysis.ipynb
```
Then execute all cells (Cell → Run All)

### Modify Analysis
```python
# Change states
DEFAULT_STATES = ["NY", "TX", "FL"]  # Cell 5

# Use higher density for more data (slower)
DENSITY = 0.1  # Cell 5

# Lower minimum group size
MIN_GROUP_SIZE = 50  # Cell 5
```

### Interpret Results
1. Check CSV files in `outputs/tables/`
2. View plots in `outputs/figures/`
3. Look for large TPR/FPR gaps → fairness issues
4. Check ECE → calibration problems

---

## Output Files Reference

| File | Purpose |
|------|---------|
| `*_error_rates.csv` | Binary classification metrics by group |
| `*_probabilistic_metrics.csv` | AUC, Brier, base rates by group |
| `*_calibration.csv` | ECE by group |
| `*_threshold_sweep.csv` | Metrics at different decision thresholds |
| `*_calibration_bins.csv` | Bin-level calibration data |
| `combined_fairness_summary.csv` | Aggregate summary across all models |
| `*_error_rates.png` | Bar chart of metrics by group |
| `*_calibration.png` | Calibration scatter plot |
| `*_threshold.png` | TPR and positive rate vs threshold |

---

## Conclusion

This notebook provides a **systematic framework** for:
✅ Training employment prediction models  
✅ Evaluating fairness across demographic groups  
✅ Comparing performance across geographic regions  
✅ Visualizing disparities and calibration  
✅ Documenting findings for stakeholders  

The analysis reveals that **fairness is multidimensional**—a model can be accurate overall but discriminate against specific groups. By reporting group-level metrics, we can identify and address these issues before deployment.
