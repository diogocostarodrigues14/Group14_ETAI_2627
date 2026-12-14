# Conditional 90-day spending

The classifier predicts whether a customer returns. Regression estimates `spend_next_90d` for a returning customer. In the current run the classifier marked **719 of 986** test purchases positive. The three fitted spend models produce one prediction for each of those same 719 IDs.

## Results with the shared classifier settings

**Random Forest with default parameters had the lowest mean annual MAE at €1,360.33.** The tuned forest had a slightly higher mean R². Ridge remains the configured model for the no-argument command. Each model has its own output files.

| Model | MAE (€) | RMSE (€) | R² |
|---|---:|---:|---:|
| Training median | 1,704.70 | 3,000.14 | −0.1883 |
| Ridge, selected inputs, default parameters | 1,520.72 | 2,417.49 | 0.2220 |
| Ridge, selected inputs, tuned | 1,465.23 | 2,396.00 | 0.2337 |
| Ridge, all 29 inputs, tuned | 1,437.89 | 2,325.77 | 0.2809 |
| Ridge, fixed 11 inputs, tuned | 1,476.82 | 2,290.16 | 0.2654 |
| Random Forest, selected inputs, default parameters | **1,360.33** | **2,201.36** | 0.3452 |
| Random Forest, selected inputs, tuned | 1,366.51 | 2,207.64 | **0.3486** |

Each row averages six complete validation years, **2019–2024**, giving equal weight to each year. Across those years, 2,271 purchases had eligible spending labels. In 2024 alone, the default forest scored €1,109.88 MAE and 0.5867 R². The partial 2025 period is excluded from the outer averages. These are conditional spend metrics on observed returners. They do not measure errors from incorrect return decisions.

The tuned Ridge with all 29 features beat the tuned Ridge with selection on MAE. This comparison does not establish whether the same holds for Random Forest. See the [Ridge runs](../results/regression_shared/yearly.csv), [fixed-input comparison](../results/regression_shared/ridge_11_vs_29/summary.csv) and [forest runs](../results/regression_shared/random_forest/yearly.csv).

## Shared preprocessing and validation

- Both entry points call [`prepare_purchases`](../src/preprocessing.py) with the data, diagnostics and preprocessing settings in [`config.yaml`](../config.yaml). They drop 65 mostly empty training rows, retain 6,469 purchases, sort by date, apply monetary and coherence checks, and create customer-history and missingness flags.
- [`build_preprocessor2`](../src/preprocessing.py) learns the 99th-percentile caps and temporal imputations on each training fold. It includes the annual-spend rule based on the 180-day history and the conditional rules for new customers. It calculates ratios and calendar features after imputation, applies the configured logarithms and robustly scales numeric columns.
- Regression takes the 29 shared numeric candidates, including `purchase_month` and `is_month_boundary`. The classifier also uses `customer_repurchase_rate_90d`, extra missingness indicators and categorical encodings. The historical return rate needs binary outcomes, so it is excluded from the spend pipeline. Neither outcome, random noise nor the purchase ID enters the regressor. The tests compare the transformed numeric values for both tasks.
- Both tasks use expanding calendar windows with four initial training years for outer validation, two for inner tuning, and a 90-day gap. The shared Optuna objective weights inner folds by the number of validation observations. Ten trials per search jointly tune the regression parameters and voting threshold. The classifier uses its own configured model and threshold.
- The preprocessor fits on all available training purchases. Selection and regression use only observed, finite, nonnegative future spend for actual returners. The final fit has 3,425 labels. Its latest purchase was 15 February 2025, before the 23 February cutoff for the first test purchase on 24 May 2025.

## Feature selection

[`SpendVoteSelector`](../src/regression.py) fits three regressors in each training fold. Random Forest and Gradient Boosting each vote when a feature's importance exceeds that model's average. Lasso votes for nonzero coefficients after standardisation. The selector keeps features meeting the vote threshold, with a fallback to the first feature tied for the most votes.

| Final fit | Minimum votes | Selected inputs |
|---|---:|---|
| [Ridge](../results/regression_shared/feature_selection.csv) | 1 | 16 inputs, α = 213.6833 |
| [Default Random Forest](../results/regression_shared/random_forest_default/feature_selection.csv) | 2 | `prior_total_spend`, `prior_std_purchase_value`, `prior_mean_gap_days`, `spend_90d`, `spend_365d`, `purchase_month` |
| [Tuned Random Forest](../results/regression_shared/random_forest/feature_selection.csv) | 3 | `spend_90d`, `spend_365d` |

The spending windows describe earlier purchases. The prediction concerns the next 90 days. The final feature lists can differ from those in individual validation folds. The tuned forest uses 131 trees, a feature fraction of 0.578 and a minimum leaf size of five. Set `feature_selection.enabled` to `false` in [`config_regression.yaml`](../config_regression.yaml) to keep all candidates.

## Reproduce the runs

Use Python 3.12 from the repository root. The saved artifacts were fitted with Python 3.12.14, scikit-learn 1.9.1, joblib 1.6.0 and Optuna 5.1.0. Use the project environment for training. SHAP, LIME and pytest are needed for explanations and tests.

```bash
python predict.py data/raw/test.csv results/regression_shared/classification.csv
python regression_main.py
python regression_main.py --model-name random_forest
python regression_main.py --model-name random_forest --no-tuning
python compare_regression_features.py
python -m pytest -q
```

The first command refreshes decisions from the saved classifier using its 0.45 threshold. A full-data refit with the current settings produced the same decisions for all 986 IDs. Use `--classification` to provide another decision file. The prediction code requires a unique binary decision for every input ID and preserves input order.

| Fit | Model under `models/` | Results under `results/regression_shared/` |
|---|---|---|
| Tuned Ridge | `regression_shared.joblib` | [Predictions](../results/regression_shared/predictions.csv) |
| Tuned forest | `regression_shared_random_forest.joblib` | [Predictions](../results/regression_shared/random_forest/predictions.csv) |
| Default forest | `regression_shared_random_forest_default.joblib` | [Predictions](../results/regression_shared/random_forest_default/predictions.csv) |

For a single stage, use `evaluate`, `train` or `predict` after the script name. To score the lowest-MAE model and regenerate its explanations, run the following commands.

```bash
python regression_main.py predict --model models/regression_shared_random_forest_default.joblib --input data/raw/test.csv --classification results/regression_shared/classification.csv --output results/regression_shared/random_forest_default/predictions.csv
python -m src.regression_explainability --model models/regression_shared_random_forest_default.joblib --output-dir results/regression_shared/explanations/random_forest_default --max-rows 150
```

The [SHAP and LIME reports](../results/regression_shared/explanations/) use 150 sampled eligible purchases. Global SHAP ranks features by average absolute contribution to model estimates in euros. Local SHAP and LIME explain the same example purchase. These reports describe fitted models, separate from the held-out validation scores.

## Earlier experiments

The [earlier integration report](REGRESSION_RESULTS.md) and [2017–2024 development results](../results/regression_marin_2017_2024/) used other preprocessing rules or validation windows. The historical notebooks `05_regression_data_experiments.ipynb` and `06_classification_and_regression.ipynb` refer to earlier APIs. Use the commands above to reproduce the current pipeline.
