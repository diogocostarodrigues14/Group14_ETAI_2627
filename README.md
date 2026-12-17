# ETAI Final Project – 90-day repurchase and spend

For every purchase, the project answers two questions:

1. **Classification** – will the customer buy again within the next 90 days (`repeat_purchase_90d`)?
2. **Regression** – if the classifier says yes, how much will the customer spend in those 90 days (`spend_next_90d`)? The current purchase is not included in that amount.

Both tasks share the same data cleaning, imputation and temporal validation. The regression only runs for purchases the classifier predicts as 1.

## 1. Setup (Mac and Windows)

The project uses **Python 3.12**. All commands are run from the project root folder.

### Option A – with uv (recommended)

[uv](https://docs.astral.sh/uv/) installs the exact package versions from `uv.lock`.

| | Mac (Terminal) | Windows (PowerShell) |
|---|---|---|
| Install uv (once) | `curl -LsSf https://astral.sh/uv/install.sh \| sh` | `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 \| iex"` |
| Install the packages | `uv sync --locked` | `uv sync --locked` |
| Run a script | `uv run python main.py` | `uv run python main.py` |

With uv, put `uv run` in front of every command in this README (for example `uv run streamlit run app.py`).

### Option B – with pip and a virtual environment

| | Mac (Terminal) | Windows (PowerShell) |
|---|---|---|
| Create the environment | `python3.12 -m venv .venv` | `py -3.12 -m venv .venv` |
| Activate it | `source .venv/bin/activate` | `.venv\Scripts\Activate.ps1` |
| Install the packages | `pip install -r requirements.txt` | `pip install -r requirements.txt` |

With the environment active, the commands below work as written (`python ...`, `streamlit ...`).

## 2. How to run

Pick what you need. All commands are run from the project root (with uv, add `uv run` in front).

### A. Only predict (seconds, no training)

The two final models are stored in the repository, so the test set can be predicted straight away:

```
python main.py predict
```

It loads `models/model.joblib` (final classifier, with its threshold 0.425) and `models/regression.joblib` (spend model), predicts the 986 purchases of `data/raw/test.csv` and writes the Kaggle submission and the combined file with the predicted spend (section 3). For another file with the same columns: `python main.py predict --input purchases.csv`.

### B. Rebuild the final models (under a minute, no tuning)

```
python main.py
```

`python main.py` never tunes: whatever `tuning.enabled` says in `config.yaml` or `config_regression.yaml`, **only the final models are trained**. For the classifier, that is the hist gradient boosting with the parameters and threshold written in `config.yaml`, which were chosen by the tuning run [20261216_163900](reports/classification/run_20261216_163900.txt). It is refitted on all the training data and gives exactly the same model as that run. No new cross-validation is done for the classifier, because the parameters were already chosen using those years and the score would be optimistic; the report shows the honest score of the tuning run instead (F1 0.756 ± 0.028). The spend model is then refitted the same way, with the fixed parameters of `config_regression.yaml` and no cross-validation either (its report shows the honest MAE €1,362.68 ± 147.20 of the tuning run [20261217_123444](reports/regression/run_20261217_123444.txt) that chose its parameters; section 6). Both models are saved and the prediction files are written.

### C. Repeat the model assessment (5–30 minutes per model)

**Classification** (section 5), 10–30 minutes per model:

1. In `config.yaml`, set `tuning.enabled: true` and `model.type` to the model (for example `random_forest`); its search space is under `tuning.search_spaces`.
2. Run `python classification_main.py`.

It runs the nested yearly cross-validation (honest scores, thresholds and overfitting checks per year), then the final tuning on all years, and saves the report in `results/classification/` and the model in `models/pipeline_<model>_<run>.joblib`. The reports of the six compared models are in [reports/classification/](reports/classification/). Set `tuning.enabled: false` again afterwards.

**Regression** (section 6), about 5 minutes:

```
python regression_main.py --stage tuned
```

It runs the nested yearly cross-validation (30 Optuna trials per year) and the final search on all years, with no change to `config_regression.yaml`. Everything goes to its own folder, `results/regression/runs/<model>_tuned_<id>/` (report, yearly scores, parameters, model and predictions). The report of the delivered model's tuning run is [reports/regression/run_20261217_123444.txt](reports/regression/run_20261217_123444.txt).

**Tuning runs never replace the delivered models** (`models/model.joblib`, `models/regression.joblib`), and `python main.py` always rebuilds them from the configs. To deliver another model, write its parameters (and, for the classifier, its threshold) in the config and run `python main.py`.

### Other commands

| Command | What it does |
|---|---|
| `python classification_main.py` | Classification only (B or C, depending on `tuning.enabled`). |
| `python regression_main.py` | Regression only: final fit of the spend model and the combined predictions (with `--stage tuned`: see C). The predictions need the saved classifier, because spend is only predicted for purchases it classifies as 1. |
| `streamlit run app.py` | Interactive app (opens at http://localhost:8501): predictions, predicted spend, customer history, seasonality, SHAP explanations and threshold analysis. |

**Changing the model used by the app.** The app always uses the delivered models, `models/model.joblib` and `models/regression.joblib`. To show another model:

1. Write its hyperparameters by hand in `config.yaml` (`model.type`, `model.params`, `feature_selection.min_votes` and the threshold in `tuning.threshold`) or in `config_regression.yaml` (`model.type`, `model.params` and `feature_selection.min_votes`). The values chosen by a tuning run are at the end of its report.
2. Run `python main.py` to rebuild the models, then reload the app page (it picks up the new model files by itself).

If you change the parameters, also update `final_run` and `honest_f1` / `honest_mae` in the config, so the reports keep pointing to the right tuning run.

The `results/` folder is created automatically and is not stored in the repository. Of `models/`, only the two final models are stored.

## 3. Outputs

| File | Content |
|---|---|
| `results/classification/submission_<model>_<run>.csv` | **Kaggle submission** written by `python main.py` / `classification_main.py`: `ID`, `repeat_purchase_90d` for the 986 test purchases. |
| `results/combined/submission_classification_<run>.csv` | The same Kaggle submission, written by `python main.py predict`. |
| `results/classification/run_<run>.txt` | Run report. Without tuning: the honest score of the tuning run, kept features and SHAP summary. With tuning: honest metrics, threshold and hyperparameters chosen for each validation year, overfitting checks and the final tuning. |
| `results/classification/runs.csv` | One line per run, to compare runs side by side. |
| `results/classification/explainability/<model>_<run>/` | SHAP bar, beeswarm and two waterfall plots, plus `shap_global.csv`. |
| `results/regression/run_<run>.txt` | Regression report of `python main.py`: parameters, kept features and the honest score of the tuning run (no CV). |
| `results/regression/runs/<model>_tuned_<id>/` | Everything from a regression tuning run (C): report with the nested yearly scores, `yearly_results.csv`, parameters, model and predictions. |
| `results/regression/explainability/` | SHAP plots of the spend model (when `explain.enabled` is true in `config_regression.yaml`). |
| `results/combined/combined_predictions.csv` | All test purchases with the repurchase decision and, when it is 1, the predicted spend (`ID`, `repeat_purchase_90d`, `spend_next_90d`). |
| `models/model.joblib`, `models/regression.joblib` | The trained classifier (with its threshold) and spend model. |
| [reports/classification/](reports/classification/), [reports/regression/](reports/regression/) | Stored in the repository: the tuning run reports behind sections 5 and 6 (the six compared classifiers and the delivered spend model). |

## 4. Configuration

| File | Content |
|---|---|
| [config.yaml](config.yaml) | Data paths, cleaning rules, imputation, features, model and parameters, threshold, tuning, temporal CV and SHAP settings. The preprocessing sections are shared by both tasks. |
| [config_regression.yaml](config_regression.yaml) | Spend model, its parameters (from the tuning run in `reports/regression/`), its honest score, feature selection, tuning and SHAP settings. |
| [requirements.txt](requirements.txt), [pyproject.toml](pyproject.toml), [uv.lock](uv.lock) | Package requirements (pip and uv). |

## 5. Model assessment strategy (classification)

**How every model is evaluated** (`classification_main.py` with `tuning.enabled: true`):

- **Yearly nested cross-validation.** Each year from 2019 to 2025 is predicted by a model trained only on earlier years, with a 90-day gap so that no training label overlaps the validation year.
- **Inner loop (choosing).** Inside the training years of each split, Optuna tries 30 combinations of hyperparameters (including `min_votes` of the feature selection). Each combination is scored by the F1 at its best threshold on the inner validation years. The best combination gives both the hyperparameters and the threshold.
- **Outer loop (evaluating).** The chosen model is trained on all the split's training years and predicts the next year with the chosen threshold. That year was never used to choose anything, so its F1 is honest.
- **Reported score.** Mean ± standard deviation of the honest F1 over the complete years 2019–2024. 2025 is reported apart because it has only 78 purchases.
- **Overfitting checks.** Train − validation F1 (does the model memorise?) and inner − outer F1 (was the choice optimistic?).
- **Final model.** The same choice is repeated on all years (inner folds only), and the winner is refitted on all the data. The Kaggle test set is never used for any choice.

**Results** (each model links to its full run report in [reports/classification/](reports/classification/); same features, same splits, 30 trials each; all metrics honest, mean ± std over 2019–2024; precision, recall and F1 at each year's inner threshold):

| Model | F1 | Precision | Recall | ROC AUC | Train − val gap | Optimism | Final threshold | Min votes | Features kept |
|---|---|---|---|---|---|---|---|---|---|
| [Hist gradient boosting](reports/classification/run_20261216_163900.txt) | **0.756 ± 0.028** | 0.683 | 0.852 | 0.793 | −0.000 | +0.002 | 0.425 | 2 | 16 |
| [Random forest](reports/classification/run_20261216_164908.txt) | 0.755 ± 0.028 | 0.695 | 0.832 | 0.791 | +0.015 | +0.006 | 0.425 | 2 | 16 |
| [XGBoost](reports/classification/run_20261216_172828.txt) | 0.753 ± 0.027 | 0.683 | 0.844 | 0.791 | +0.015 | +0.006 | 0.400 | 1 | 26 |
| [Oblique random forest](reports/classification/run_20261216_174853.txt) | 0.751 ± 0.022 | 0.699 | 0.815 | 0.791 | +0.032 | +0.008 | 0.450 | 1 | 26 |
| [Logistic regression](reports/classification/run_20261216_170541.txt) | 0.748 ± 0.023 | 0.703 | 0.802 | 0.788 | +0.001 | +0.010 | 0.425 | 1 | 26 |
| [AdaBoost](reports/classification/run_20261216_173818.txt) | 0.746 ± 0.021 | 0.724 | 0.776 | 0.785 | −0.016 | +0.011 | 0.475 | 1 | 26 |
| *No model (always "returns")* | *0.713* | | | | | | | | |

**Reading the table**

- Every model beats the no-model floor (0.713), by 0.03–0.04 F1.
- The differences between models (at most 0.010) are much smaller than the variation between years (± ≈ 0.025), so the six models are practically tied.
- No model overfits: train − validation gaps stay within ±0.03 and the optimism of the tuning is at most +0.011.
- The thresholds chosen on the inner folds stay between 0.40 and 0.475 for every model, so the choice of threshold is stable.
- 2022 is the hardest year for every model: it has the lowest repurchase rate (48 % against 52–63 % in the other years).

**Final choice.** The delivered classifier is the **hist gradient boosting** model (highest honest F1, no overfitting, threshold 0.425). Its parameters and threshold are in `config.yaml`, and `python main.py` rebuilds it exactly. The random forest, practically tied and from a different family, was used only as a second Kaggle submission.

## 6. Model assessment strategy (regression)

- **Population:** only purchases where the customer returned and the spend is known (3,425 purchases).
- **Metric:** MAE in euros. The spend is skewed (median €986, mean €1,922), so absolute error is preferred; RMSE and R² are reported too.
- **Validation:** the same yearly expanding window as the classification (2019–2024, 90-day gap). The tuned models were tuned with Optuna (30 trials) inside each year's training window.
- **Features:** 29 candidates, kept by voting (random forest, gradient boosting and Lasso).

> **Note on the regression notebooks.** Notebooks 03 and 04 are stored already run, so their tables and plots can be read directly. Notebook 03 read the comparison results from an `experiments/` folder that is not part of the repository, so it cannot be re-run as it is, and its links to that folder do not open.

Full comparison in [notebooks/03_regression_experiments.ipynb](notebooks/03_regression_experiments.ipynb), mean over 2019–2024:

| Model | Setting | MAE | MAE SD | RMSE | R² |
|---|---|---|---|---|---|
| Random forest | default | €1,357.50 | €180.16 | €2,187.82 | 0.352 |
| **[Random forest](reports/regression/run_20261217_123444.txt)** | **tuned** | **€1,362.68** | €147.20 | €2,196.39 | 0.351 |
| Gradient boosting | tuned | €1,366.47 | €153.18 | €2,199.52 | 0.342 |
| Decision tree | tuned | €1,413.77 | €157.32 | €2,232.74 | 0.321 |
| Gradient boosting | default | €1,417.83 | €186.04 | €2,320.91 | 0.253 |
| Ridge | tuned | €1,433.16 | €161.35 | €2,335.75 | 0.272 |
| Decision tree | default | €1,439.09 | €163.74 | €2,280.54 | 0.286 |
| Ridge | default | €1,537.12 | €115.93 | €2,431.01 | 0.207 |
| *Median (no model)* | *baseline* | *€1,704.70* | *€246.68* | *€3,000.14* | *−0.188* |

**Final choice.** Random forest, the best family (both settings at the top, about 20 % better than the median baseline). The delivered model is the **tuned** version: the default one is only €5 better on average (0.4 %, far less than the year-to-year variation), while the tuned one won 4 of the 6 years and is more stable (SD €147 vs €180). Its parameters come from the final Optuna search on all years (135 trees, 6 features kept; [config_regression.yaml](config_regression.yaml)), so its honest score is the tuned row: **MAE €1,362.68**.

**Tuning run of the delivered model.** `python regression_main.py --stage tuned` repeats this procedure (nested yearly CV with 30 Optuna trials per year, then the final search on all years) and writes everything to its own folder in `results/regression/runs/`, without touching `models/regression.joblib`. Its report, [reports/regression/run_20261217_123444.txt](reports/regression/run_20261217_123444.txt), gives the same honest MAE (€1,362.68 ± 147.20, per year from €1,201 to €1,581, against €1,705 for the median baseline) and ends with exactly the parameters of `config_regression.yaml`, so the delivered model is the result of this search.

## 7. Final Kaggle submissions

The two files submitted as final on Kaggle are stored in [final_submissions/](final_submissions/) (`ID`, `repeat_purchase_90d` for the 986 test purchases):

| File | Model | Settings | Honest F1 (2019–2024) | Predicted 1 |
|---|---|---|---|---|
| [ATI_Group_14_Version_hist_gradient_boosting.csv](final_submissions/ATI_Group_14_Version_hist_gradient_boosting.csv) | **Hist gradient boosting** (main, the delivered model) | Tuning run [20261216_163900](reports/classification/run_20261216_163900.txt): threshold 0.425, `min_votes` 2, 16 features; the same parameters are in `config.yaml` | 0.756 ± 0.028 | 743 |
| [ATI_Group_14_Version_random_forest.csv](final_submissions/ATI_Group_14_Version_random_forest.csv) | Random forest (extra) | Tuning run [20261216_164908](reports/classification/run_20261216_164908.txt): threshold 0.425, `min_votes` 2, 16 features | 0.755 ± 0.028 | 748 |

The first file is exactly what `python main.py` and `python main.py predict` produce with the delivered model. Both were chosen by honest validation (section 5), not by the public leaderboard.
