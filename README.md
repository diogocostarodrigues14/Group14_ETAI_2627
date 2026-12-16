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

| Command | What it does |
|---|---|
| `python main.py` | **Final pipeline.** Trains the classifier and the spend model with the fixed parameters in the config files (no tuning), saves both models and writes all prediction files. |
| `python main.py predict` | Uses the two saved models to predict `data/raw/test.csv` without retraining. |
| `python main.py predict --input purchases.csv` | Same, for another file with the columns of `data/raw/test.csv`. |
| `python main_teste2.py` | Classification only. With `tuning.enabled: true` in `config.yaml` it runs the nested tuning used to choose the model (section 4). |
| `python regression_main.py` | Regression only (validation, final fit, spend predictions). Needs the saved classifier for the conditional predictions. |
| `streamlit run app.py` | Interactive app (opens at http://localhost:8501): predictions, predicted spend, customer history, seasonality, SHAP explanations and threshold analysis. Run `python main.py` first. |
| `python -m pytest tests -q` | Unit tests. |

The `models/` and `results/` folders are created automatically and are not stored in the repository: `python main.py` rebuilds them in a few minutes.

## 3. Outputs

| File | Content |
|---|---|
| `results/classification/submission_<model>_<run>.csv` | **Kaggle submission**: `ID`, `repeat_purchase_90d` for the 986 test purchases. |
| `results/classification/run_<run>.txt` | Full report: yearly CV scores, threshold table, tuning report and SHAP summary. |
| `results/classification/runs.csv` | One line per run, to compare runs side by side. |
| `results/classification/explainability/<model>_<run>/` | SHAP bar, beeswarm and two waterfall plots, plus `shap_global.csv`. |
| `results/regression/` | Spend predictions (`ID`, `spend_next_90d`) for the purchases predicted as 1, report, yearly scores, selected features and SHAP plots (`explainability/`). |
| `results/combined/combined_predictions.csv` | All test purchases with the repurchase decision and, when it is 1, the predicted spend. |
| `models/model.joblib`, `models/regression.joblib` | The trained classifier (with its threshold) and spend model. |

## 4. Configuration

| File | Content |
|---|---|
| [config.yaml](config.yaml) | Data paths, cleaning rules, imputation, features, model and parameters, threshold, tuning, temporal CV and SHAP settings. The preprocessing sections are shared by both tasks. |
| [config_regression.yaml](config_regression.yaml) | Spend model, its parameters, feature selection, tuning and SHAP settings. |
| [requirements.txt](requirements.txt), [pyproject.toml](pyproject.toml), [uv.lock](uv.lock) | Package requirements (pip and uv). |
