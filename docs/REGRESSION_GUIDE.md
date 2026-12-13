# Regression workstream — ETAI 2026/27

This document describes the regression component only. The classification pipeline and Streamlit dashboard remain under Diogo and Matilde's ownership. The regression module consumes the classification decisions by `ID`; it does not train or modify the classifier.

## Design

The task estimates `spend_next_90d` conditional on a customer returning within 90 days.

- The feature-preparation stage uses every eligible historical purchase in the training window. This allows historical feature statistics and imputations to use the available purchase history.
- The regression estimator itself is fitted only on rows where `repeat_purchase_90d == 1` and `spend_next_90d` is observed and non-negative.
- Non-returners and returners without an observed spend label remain available to the temporal feature-preparation stage, but never become regression target observations.
- The common `YearlyExpandingWindowSplit` is reused. It validates one calendar year at a time and removes the 90 calendar days immediately before each validation year from training.
- Validation metrics are computed only on labelled returners. The latest incomplete calendar year is excluded.
- The same Optuna-based `tune_pipeline` utility used by the classification pipeline is used for regression hyperparameter tuning.

### Shared and task-specific preprocessing

The regression pipeline reuses the group's `clean_dataset`, feature/target splitting, percentile capper, temporal imputer and new-customer conditional-imputation rules. Regression-specific safeguards mask invalid or incoherent spend history rather than taking absolute values. Same-day records are treated as simultaneous when expanding imputation statistics are computed, so an arbitrary row order cannot affect another purchase on the same date.

Classification-only transformations are intentionally not used for the continuous spend target: `CustomerRepurchaseRate` is a target-derived classification feature, and `TemporalTargetEncoder` is not suitable for this regression target. The selected regression feature set is configured independently in `config_regression.yaml`.

The selected starting feature set, `without_current_basket`, excludes the four current-basket predictors and retains the historical spending, frequency and timing variables used in Marin's baseline. Other feature sets are retained in the YAML for controlled development experiments. The optional `clientes.csv` table was examined in Marin's notebook: `customer_type` is missing for all 1,143 customer records, while `customer_since_year` is available. Adding customer age at registration produced slightly worse MAE in the three reported development years and was strongly correlated (0.894) with the existing tenure feature, so it is not included in the current regression feature set.

## Files added for regression

- `config_regression.yaml`: separate task configuration; does not change `config.yaml`.
- `regression_main.py`: command-line entry point.
- `src/regression.py`: data preparation, conditional regressor, temporal CV, tuning, training and batch prediction.
- `src/regression_preprocessing.py`: regression adapter around shared preprocessing components.
- `src/regression_explainability.py`: global/local SHAP and local LIME explanations.
- `tests/test_regression.py`: regression-specific tests.

## Run from the repository root

Use Python 3.12 and create a virtual environment:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On macOS:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Run the regression chronological model comparison (four algorithms on the common `without_current_basket` feature set, plus a three-way feature-set comparison for Ridge, expanding yearly windows, 90-day gap, 10 Optuna trials per inner search). This includes a feature-selection comparison between all predictors, no current-basket predictors and the isolated shared annual-spend-imputation feature set:

```bash
python regression_main.py evaluate --config config_regression.yaml
```

The evaluation writes per-fold scores and the model-selection summary under `results/`. Model selection is based on the outer chronological validation results, not the previously inspected 2024–2025 internal holdout.

Train the selected regression model. The selection YAML produced by `evaluate` is used when available; otherwise the regression config's defaults are used:

```bash
python regression_main.py train --config config_regression.yaml --trials 10
```

Generate spending predictions for the classifier's positive rows. The classification file must contain one decision for every input `ID`:

```bash
python regression_main.py predict --config config_regression.yaml --input data/raw/test.csv --classification results/submission.csv --output results/regression_predictions.csv
```

The regression output contains only classifier-positive rows and has columns `ID`, `repeat_purchase_90d`, and `spend_next_90d`. It is aligned by `ID`, not by incidental row positions. The script validates that the classification file has exactly the same unique IDs as the prediction input.

Generate explanations for the fitted regression model:

```bash
python -m src.regression_explainability --config config_regression.yaml --max-rows 150
```

Run regression tests:

```bash
python -m pytest -q tests/test_regression.py
```

## Current development evidence and limitations

The initial integration smoke evaluation used one Optuna trial per model/fold to verify the pipeline, not to make a final model choice. The configured evaluation compares all four algorithms on the common `without_current_basket` feature set, then separately compares the three feature sets for Ridge. A subsequent five-trial Ridge run was interrupted by the execution time limit in this working environment before all six folds finished; no partial five-trial result is reported as complete. Across the six complete validation years 2019–2024 and the `without_current_basket` feature set, the preliminary mean yearly MAE was:

| Model | Preliminary mean yearly MAE (€) |
|---|---:|
| Ridge | 1,347.25 |
| Random Forest | 1,372.99 |
| Gradient Boosting | 1,429.01 |
| Decision Tree | 1,486.75 |

These are one-trial smoke results, not final tuned results. They were generated before the later `AnnualSpendCoherenceClipper` correction and are retained only as historical integration evidence under `results/preliminary_preclip/`. The model-family screening table is `results/preliminary_preclip/regression_preliminary_comparison_one_trial.csv`; the Ridge feature-set screening is `results/preliminary_preclip/regression_preliminary_feature_sets_one_trial.csv`. The fold-level files carry `optuna_trials=1` so they cannot be mistaken for the final search. The initial 2023 quick check on 300 labelled returners (also before the clipper correction) gave Ridge MAE €1,244.45, RMSE €2,311.99 and R² 0.518 for the same feature set. These preliminary scores must not be used to select the final model after the preprocessing correction. Different windows should not be compared as if they were the same evaluation.

Marin's historical 2023 and 2024–2025 results are preserved in the original regression reports and notebooks. The 2024–2025 holdout was later compared across alternative imputations in the notebooks, so it is not an untouched holdout and must not be used for further model selection. Use the complete-year chronological development validation for decisions.

The current environment used to run the initial checks was Python 3.13, not the repository's recommended Python 3.12. SHAP was exercised successfully using a smoke-test artifact. LIME was not installed in that environment, so LIME output has not yet been verified there; the dependency and implementation are included.

The model in `models/regression_model.joblib` must be created by the `train` command after the final model-selection run. Any artifact explicitly named `*_smoke_test.joblib` is retained only as development evidence and must not be submitted as the final model.
