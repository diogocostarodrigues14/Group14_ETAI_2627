"""
Saving each run's results to disk.

Printing to the terminal is fine while you're watching it happen, but it's gone the moment you scroll past it or close the window. This module writes the full report (accuracy, classification report, fairness table) to a timestamped file in `results/` instead, so youcan open it again later, or compare two runs side by side after changing something in config.yaml.
"""
import os
from datetime import datetime
import pandas as pd

def save_scores(path: str, row: dict) -> pd.DataFrame:
# Appends one run, ranks runs by mean score, and returns the scoreboard.
    runs = pd.read_csv(path, dtype={"run": str}) if os.path.exists(path) else pd.DataFrame()
    runs = pd.concat([runs, pd.DataFrame([row])], ignore_index=True)
    runs = runs.sort_values("mean", ascending=False, kind="stable").reset_index(drop=True)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    runs.to_csv(path, index=False)
    return runs

def save_run(results_dir: str, run: str, config: dict, report_text: str) -> str:
# Writes the run's settings and full report to `results_dir/run_<run>.txt` and returns the path.
    os.makedirs(results_dir, exist_ok=True)
    path = os.path.join(results_dir, f"run_{run}.txt")

    cv = config.get("cv", {})
    yearly_cv = config.get("yearly_cv")
    tuning = config.get("tuning", {})
    if not tuning.get("enabled"):
        tuning_line = "off"
    elif yearly_cv:
        tuning_line = (
            f"Optuna, {tuning['n_trials']} trials, nested yearly CV "
            f"(inner initial_train_years="
            f"{yearly_cv.get('inner_initial_train_years', 1)}; "
            "fold count varies by outer period)  "
            f"random_state={tuning['random_state']}"
        )
    else:
        tuning_line = (
            f"Optuna, {tuning['n_trials']} trials x {tuning['n_splits']} folds, "
            f"nested CV  random_state={tuning['random_state']}"
        )
    selection = config.get("feature_selection") or {}
    selection_line = (f"VoteSelector, min_votes={selection.get('min_votes', 2)}"
                      f"{' (final, from tuning)' if tuning.get('enabled') else ''}"
                      if selection.get("enabled") else "off")
    percentile_cap = config.get("preprocessing", {}).get("percentile_cap", {})
    cap_columns = percentile_cap.get("columns", [])
    cap_line = (
        f"Upper percentile cap: q={percentile_cap.get('quantile', 0.99)}  "
        f"columns={cap_columns}\n"
        if cap_columns else ""
    )
    if yearly_cv:
        years = yearly_cv.get("validation_years")
        years_line = f"  validation years: {years}\n" if years else ""
        cv_line = (
            f"CV: yearly expanding window  date_column={yearly_cv.get('date_column', 'purchase_date')}  "
            f"initial_train_years={yearly_cv.get('initial_train_years', 2)}  "
            f"gap_days={yearly_cv.get('gap_days', 0)}\n"
            f"{years_line}"
        )
    else:
        cv_line = (
            f"CV: {cv.get('n_splits', 'n/a')} stratified folds  "
            f"shuffle={cv.get('shuffle', True)}  random_state={cv.get('random_state')}\n"
        )
    data = config.get("data", {})
    test_set = config.get("test_set")
    if test_set:
        test_line = (
            f"Locked test set: size={test_set.get('size', 'n/a')}  "
            f"random_state={test_set.get('random_state', 'n/a')}  (not evaluated)\n"
        )
    elif data.get("test_path"):
        test_line = (
            f"External test file: {data['test_path']}  "
            "(predictions only; not used for model selection)\n"
        )
    else:
        test_line = "Test set: configured by the current split strategy.\n"
    header = (
        f"Run: {run}\n"
        f"Model: {config['model']['type']}  params={config['model'].get('params')}\n"
        f"Preprocessing: encoder={config['preprocessing']['encoder']}  "
        f"scaler={config['preprocessing']['scaler']}  "
        f"numeric imputer={config['preprocessing'].get('imputation', {}).get('numeric_strategy', 'median')}\n"
        f"{cap_line}"
        f"{cv_line}"
        f"Metrics: {cv.get('metrics', [])}  selection metric: {cv.get('selection_metric', 'n/a')}\n"
        f"Feature selection: {selection_line}\n"
        f"Tuning: {tuning_line}\n"
        f"{test_line}"
        + "=" * 60 + "\n\n"
    )

    with open(path, "w") as f:
        f.write(header + report_text)
    return path