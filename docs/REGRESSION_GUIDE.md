# Conditional 90-day spending

The classifier predicts whether a customer returns. Regression estimates `spend_next_90d` for a returning customer. In the current run, the classifier marked **719 of 986** test purchases positive. The final regression model produces one conditional spend prediction for each of those 719 IDs.

## Final regression model

The final model selected for conditional spend prediction is a tuned Random Forest using the `group_numeric_29` feature set. Four algorithms were compared using 30 Optuna trials per model and six chronological validation years (2019–2024).

| Model | Mean MAE (€) | MAE SD (€) | Mean RMSE (€) | Mean R² |
|---|---:|---:|---:|---:|
| **Random Forest** | **1,362.68** | 147.20 | **2,196.39** | **0.3512** |
| Gradient Boosting | 1,366.47 | 153.18 | 2,199.52 | 0.3415 |
| Decision Tree | 1,413.77 | 157.32 | 2,232.74 | 0.3212 |
| Ridge | 1,433.16 | 161.35 | 2,335.75 | 0.2716 |

The comparison used the same 2,271 eligible validation purchases across six years. Each year contributes equally to the reported mean scores. Random Forest achieved the lowest mean MAE, although its advantage over Gradient Boosting was small (approximately €3.80 per purchase). The results support Random Forest as the selected model, but do not indicate a decisive difference between the two leading algorithms.

The final fitted model is saved as `models/regression_shared_random_forest.joblib`. It was trained on 3,425 labelled returning customers. Its final feature-selection step retained six inputs:

- `prior_total_spend`
- `prior_mean_purchase_value`
- `prior_std_purchase_value`
- `spend_90d`
- `spend_365d`
- `purchase_month`

The final model generated 719 conditional spend predictions for the 719 purchases classified as positive. These predictions are saved in `results/regression_shared/predictions_random_forest.csv`.

These are conditional spend metrics on observed returners. They do not measure errors from incorrect return decisions, and the supplied test data does not contain the future spending labels needed to calculate test-set regression accuracy.

## Shared preprocessing and validation

- Both entry points call [`prepare_purchases`](../src/preprocessing.py) with the data, diagnostics and preprocessing settings in [`config.yaml`](../config.yaml). They drop 65 mostly empty training rows, retain 6,469 purchases, sort by date, apply monetary and coherence checks, and create customer-history and missingness flags.
- [`build_preprocessor2`](../src/preprocessing.py) learns the 99th-percentile caps and temporal imputations on each training fold. It includes the annual-spend rule based on the 180-day history and the conditional rules for new customers. It calculates ratios and calendar features after imputation, applies the configured logarithms and robustly scales numeric columns.
- Regression starts from the 29 shared numeric candidates, including `purchase_month` and `is_month_boundary`. The classifier also uses `customer_repurchase_rate_90d`, extra missingness indicators and categorical encodings. The historical return rate needs binary outcomes, so it is excluded from the spend pipeline. Neither outcome, random noise nor the purchase ID enters the regressor. The tests compare the transformed numeric values for both tasks.
- Both tasks use expanding calendar windows with four initial training years for outer validation, two for inner tuning, and a 90-day gap. The regression model comparison used 30 Optuna trials per algorithm. The classifier uses its own configured model and threshold.
- The preprocessor fits on the available training purchases. Selection and regression use only observed, finite, nonnegative future spend for actual returners. The final regression fit has 3,425 labels. Its latest purchase was 15 February 2025, before the 90-day cutoff for the first test purchase on 24 May 2025.

## Feature selection

[`SpendVoteSelector`](../src/regression.py) fits three regressors in each training fold. Random Forest and Gradient Boosting each vote when a feature's importance exceeds that model's average. Lasso votes for nonzero coefficients after standardisation. The selector keeps features meeting the vote threshold, with a fallback to the first feature tied for the most votes.

The final fitted Random Forest used a minimum vote threshold of two and retained the following six features:

| Final model | Minimum votes | Selected inputs |
|---|---:|---|
| Random Forest (`group_numeric_29`) | 2 | `prior_total_spend`, `prior_mean_purchase_value`, `prior_std_purchase_value`, `spend_90d`, `spend_365d`, `purchase_month` |

The spending windows describe earlier purchases. The prediction concerns the next 90 days. The final feature list is the result of fitting the selector on the final training data; individual validation folds can select different features.

## Regression explainability

SHAP and LIME explanations were generated using the final fitted Random Forest saved at `models/regression_shared_random_forest.joblib`. The explainability run used the `group_numeric_29` feature set and the six features selected by the final model.

The run explained a sample of 150 returning purchases, using seed 42. The metadata confirms the selected model, feature set, number of selected features and number of explained purchases.

The generated files are saved in `results/regression_shared/explanations/random_forest_final/`:

| File | Description |
|---|---|
| `explanation_metadata.csv` | Model and explanation run metadata, including the local example prediction |
| `shap_global.csv` | Global SHAP feature importance values |
| `shap_global.png` | Global SHAP feature importance plot |
| `shap_local.csv` | Local SHAP values for the example purchase |
| `lime_local.csv` | Local LIME feature contributions |
| `lime_local.html` | Interactive local LIME explanation |

The local example uses purchase ID `10006632`, with a predicted conditional spend of approximately **€1,072.40**. The SHAP base value for this explanation is approximately **€1,993.21**.

SHAP and LIME provide complementary explanations of the fitted model. The global SHAP output describes feature importance across the explained sample, while the local SHAP and LIME outputs describe contributions for an individual prediction. These explanations describe model behaviour and should not be interpreted as causal effects.

## Reproduce the runs

Use the project Python environment from the repository root. SHAP, LIME and pytest are needed for explanations and tests.

To evaluate the regression models with 30 trials:

```powershell
uv run python regression_main.py evaluate --config config_regression.yaml --trials 30
```

To train the final Random Forest:

```powershell
uv run python regression_main.py train --config config_regression.yaml --model-name random_forest --feature-set group_numeric_29 --trials 30
```

To generate conditional spend predictions using the saved final model:

```powershell
uv run python regression_main.py predict `
    --config config_regression.yaml `
    --input data/raw/test.csv `
    --classification results/regression_shared/classification.csv `
    --output results/regression_shared/predictions_random_forest.csv `
    --model models/regression_shared_random_forest.joblib
```

To generate SHAP and LIME explanations using the final Random Forest:

```powershell
uv run python -m src.regression_explainability `
    --config config_regression.yaml `
    --model models/regression_shared_random_forest.joblib `
    --output-dir results/regression_shared/explanations/random_forest_final `
    --max-rows 150 `
    --seed 42
```

The classification file must contain a unique binary decision for every input ID. Regression generates predictions only for purchases classified as positive and preserves the input IDs.

The final model, prediction and explanation files are:

| Item | Path |
|---|---|
| Final Random Forest model | `models/regression_shared_random_forest.joblib` |
| Classification decisions | `results/regression_shared/classification.csv` |
| Final conditional spend predictions | `results/regression_shared/predictions_random_forest.csv` |
| SHAP and LIME explanations | `results/regression_shared/explanations/random_forest_final/` |