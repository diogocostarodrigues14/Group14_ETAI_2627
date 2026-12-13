"""Conditional 90-day spend modelling using the group's temporal pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import optuna
import yaml
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, get_scorer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from src.preprocessing import (
    clean_dataset,
    drop_duplicate_rows,
    drop_empty_rows,
    split_features_target,
)
from src.regression_preprocessing import build_regression_preprocessor
from src.temporal_split import YearlyExpandingWindowSplit
from src.tuning_yearly import tune_pipeline

SPEND_TARGET = "spend_next_90d"
RETURN_TARGET = "repeat_purchase_90d"


class ConditionalSpendRegressor(BaseEstimator, RegressorMixin):
    """Fit preprocessing on historical purchases and the model on labelled returners.

    The X matrix includes all purchases available in the training window. The
    continuous spend estimator is fitted only where spend_next_90d is observed
    and repeat_purchase_90d == 1 (the target is masked before this estimator is
    called). This lets the shared imputation learn from the full historical
    purchase population without treating non-returners as spend observations.
    """

    def __init__(self, preprocessor, estimator):
        self.preprocessor = preprocessor
        self.estimator = estimator

    def fit(self, X, y):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("ConditionalSpendRegressor requires a pandas DataFrame.")

        target = pd.Series(np.asarray(y, dtype=float), index=X.index)
        labelled = target.notna() & np.isfinite(target) & target.ge(0)
        if int(labelled.sum()) < 2:
            raise ValueError("At least two returning purchases with observed spend are required.")

        self.preprocessor_ = clone(self.preprocessor)
        transformed = self.preprocessor_.fit_transform(X, target)
        transformed = np.asarray(transformed, dtype=float)
        if transformed.shape[0] != len(X):
            raise RuntimeError("Preprocessing changed the number of purchase rows.")

        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(transformed[labelled.to_numpy()], target.loc[labelled].to_numpy())
        self.n_training_purchases_ = int(len(X))
        self.n_labelled_returners_ = int(labelled.sum())
        self.feature_names_out_ = self._get_feature_names()
        return self

    def predict(self, X):
        if not hasattr(self, "estimator_"):
            raise RuntimeError("ConditionalSpendRegressor must be fitted first.")
        transformed = np.asarray(self.preprocessor_.transform(X), dtype=float)
        predictions = np.asarray(self.estimator_.predict(transformed), dtype=float)
        return np.maximum(predictions, 0.0)

    def _get_feature_names(self):
        try:
            transformer = self.preprocessor_.named_steps["columns"]
            return np.asarray(transformer.get_feature_names_out(), dtype=str)
        except Exception:
            count = int(getattr(self.estimator_, "n_features_in_", 0))
            return np.asarray([f"feature_{i}" for i in range(count)], dtype=str)


class ReturnerOnlyYearlySplit:
    """Use the shared calendar-year split but score only labelled returners."""

    def __init__(self, date_column="purchase_date", initial_train_years=4,
                 gap_days=90, exclude_partial_year=True):
        self.date_column = date_column
        self.initial_train_years = initial_train_years
        self.gap_days = gap_days
        self.exclude_partial_year = exclude_partial_year

    def split(self, X, y=None, groups=None):
        base = YearlyExpandingWindowSplit(
            date_column=self.date_column,
            initial_train_years=self.initial_train_years,
            gap_days=self.gap_days,
        )
        target = pd.Series(np.asarray(y, dtype=float), index=np.arange(len(X))) if y is not None else None
        dates = pd.to_datetime(X[self.date_column], errors="coerce").reset_index(drop=True)
        last_date = dates.max()
        partial_year = None
        if self.exclude_partial_year and pd.notna(last_date):
            year_end = pd.Timestamp(year=last_date.year, month=12, day=31)
            if last_date < year_end:
                partial_year = int(last_date.year)

        for train_indices, val_indices in base.split(X, y, groups):
            if partial_year is not None:
                val_years = dates.iloc[val_indices].dt.year.unique()
                if len(val_years) and int(val_years[0]) == partial_year:
                    continue
            if target is not None:
                val_indices = val_indices[target.iloc[val_indices].notna().to_numpy()]
            if len(train_indices) and len(val_indices):
                yield train_indices, val_indices

    def get_n_splits(self, X=None, y=None, groups=None):
        if X is None:
            raise ValueError("X is required to count chronological folds.")
        return sum(1 for _ in self.split(X, y, groups))


def _read_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as file:
        return yaml.safe_load(file)


def _prepare_frame(raw: pd.DataFrame, config: dict, training: bool) -> pd.DataFrame:
    """Apply the shared target-agnostic cleaning with regression-safe validity rules."""
    frame = raw.copy()
    if not training:
        frame["__prediction_order"] = np.arange(len(frame))
    if "purchase_date" not in frame:
        raise KeyError("Data must contain purchase_date.")
    frame["purchase_date"] = pd.to_datetime(frame["purchase_date"], errors="coerce")

    if training:
        if RETURN_TARGET not in frame or SPEND_TARGET not in frame:
            raise KeyError("Training data must contain both regression and return targets.")
        return_flag = pd.to_numeric(frame[RETURN_TARGET], errors="coerce")
        spend = pd.to_numeric(frame[SPEND_TARGET], errors="coerce")
        # A zero recorded for a non-returner is not a regression training label.
        frame[SPEND_TARGET] = spend.where(return_flag.eq(1))
        # Match the group's raw-data preparation before target-specific cleaning.
        frame, _ = drop_empty_rows(frame, min_missing_share=0.9)
        id_col = config["diagnostics"].get("id_column", "ID")
        frame = drop_duplicate_rows(frame, id_col)

    diagnostics = config["diagnostics"].copy()
    # The classification cleaner takes absolute values for selected variables.
    # For regression, negative historical values are invalid, not positive values.
    diagnostics["abs_columns"] = []
    frame = clean_dataset(frame, diagnostics)

    if training:
        frame = frame.loc[frame["purchase_date"].notna()].copy()
        frame = frame.sort_values(["purchase_date", config["diagnostics"].get("id_column", "ID")], kind="stable")
    else:
        # The shared clean_dataset sorts chronologically for temporal transforms.
        # Restore the supplied row order before pairing X with the input IDs.
        frame = frame.sort_values("__prediction_order", kind="stable").drop(columns="__prediction_order")
    return frame.reset_index(drop=True)


def prepare_training_data(raw: pd.DataFrame, config: dict):
    frame = _prepare_frame(raw, config, training=True)
    preprocessing = config["preprocessing"]
    X, y = split_features_target(
        frame,
        config["data"],
        preprocessing.get("mnar_indicator_sources", []),
    )
    y = pd.to_numeric(y, errors="coerce")
    return X.reset_index(drop=True), y.reset_index(drop=True), frame


def prepare_prediction_data(raw: pd.DataFrame, config: dict):
    frame = _prepare_frame(raw, config, training=False)
    X, _ = split_features_target(
        frame,
        config["data"],
        config["preprocessing"].get("mnar_indicator_sources", []),
    )
    return X.reset_index(drop=True), frame


def make_regression_models(random_state: int):
    return {
        "ridge": Ridge(alpha=100.0),
        "decision_tree": DecisionTreeRegressor(
            max_depth=4, min_samples_leaf=25, random_state=random_state
        ),
        "random_forest": RandomForestRegressor(
            n_estimators=180, max_features=0.8, min_samples_leaf=10,
            random_state=random_state, n_jobs=1,
        ),
        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=180, learning_rate=0.05, max_depth=2,
            min_samples_leaf=10, random_state=random_state,
        ),
    }


def build_regression_pipeline(config: dict, model_name: str | None = None,
                              feature_set: str | None = None):
    settings = config["regression"]
    model_name = model_name or settings.get("selected_model", "ridge")
    feature_set = feature_set or settings.get("feature_set", "shared_annual_imputation")
    models = make_regression_models(int(config["preprocessing"].get("random_state", 42)))
    if model_name not in models:
        raise ValueError(f"Unknown regression model '{model_name}'. Choose from {sorted(models)}.")

    preprocessor = build_regression_preprocessor(config["preprocessing"], feature_set)
    estimator = models[model_name]
    return Pipeline([("model", ConditionalSpendRegressor(preprocessor, estimator))])


def _search_spaces(config: dict, model_name: str) -> dict:
    return config["regression"]["search_spaces"][model_name]


def _inner_splitter(config: dict):
    cv = config["yearly_cv"]
    return ReturnerOnlyYearlySplit(
        date_column=cv["date_column"],
        initial_train_years=int(cv["inner_initial_train_years"]),
        gap_days=int(cv["gap_days"]),
        exclude_partial_year=True,
    )


def _outer_splitter(config: dict):
    cv = config["yearly_cv"]
    return ReturnerOnlyYearlySplit(
        date_column=cv["date_column"],
        initial_train_years=int(cv["initial_train_years"]),
        gap_days=int(cv["gap_days"]),
        exclude_partial_year=True,
    )


def _score_regression(y_true, prediction) -> dict:
    return {
        "MAE": float(mean_absolute_error(y_true, prediction)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, prediction))),
        "R2": float(r2_score(y_true, prediction)) if len(y_true) > 1 else float("nan"),
        "n_validation_returners": int(len(y_true)),
    }


def evaluate_models(
    config: dict,
    X: pd.DataFrame,
    y: pd.Series,
    n_trials: int | None = None,
    model_names: list[str] | None = None,
    feature_sets: list[str] | None = None,
):
    """Tune four models inside each outer chronological development fold."""
    settings = config["regression"]
    random_state = int(config["preprocessing"].get("random_state", 42))
    outer_cv = _outer_splitter(config)
    trial_count = int(n_trials or settings.get("n_trials", 8))
    scorer = get_scorer("neg_mean_absolute_error")
    output_rows = []

    outer_folds = list(outer_cv.split(X, y))
    model_names = model_names or list(make_regression_models(random_state))
    unknown_models = sorted(set(model_names) - set(make_regression_models(random_state)))
    if unknown_models:
        raise ValueError(f"Unknown regression models: {unknown_models}")

    if feature_sets is not None:
        model_feature_pairs = [
            (model_name, feature_set)
            for model_name in model_names
            for feature_set in feature_sets
        ]
    else:
        configured_pairs = settings.get("model_feature_sets")
        if configured_pairs:
            model_feature_pairs = [
                (model_name, feature_set)
                for model_name in model_names
                for feature_set in configured_pairs.get(
                    model_name,
                    settings.get("feature_sets_to_compare", [settings.get("feature_set", "without_current_basket")]),
                )
            ]
        else:
            configured_sets = settings.get(
                "feature_sets_to_compare", [settings.get("feature_set", "without_current_basket")]
            )
            model_feature_pairs = [
                (model_name, feature_set)
                for model_name in model_names
                for feature_set in configured_sets
            ]

    for model_name, feature_set in model_feature_pairs:
        for fold_number, (train_idx, validation_idx) in enumerate(outer_folds, start=1):
                X_train, y_train = X.iloc[train_idx].reset_index(drop=True), y.iloc[train_idx].reset_index(drop=True)
                X_validation = X.iloc[validation_idx].reset_index(drop=True)
                y_validation = y.iloc[validation_idx].reset_index(drop=True)
                inner_cv = _inner_splitter(config)
                pipeline = build_regression_pipeline(config, model_name, feature_set)

                # The same Optuna-based temporal tuning utility used by classification.
                best_pipeline, study = tune_pipeline(
                    pipeline=pipeline,
                    X=X_train,
                    y=y_train,
                    cv=inner_cv,
                    scorer=scorer,
                    search_space=_search_spaces(config, model_name),
                    n_trials=trial_count,
                    random_state=random_state + fold_number,
                    n_jobs=1,
                )
                best_pipeline.fit(X_train, y_train)
                predictions = best_pipeline.predict(X_validation)
                metrics = _score_regression(y_validation, predictions)
                output_rows.append({
                    "model": model_name,
                    "feature_set": feature_set,
                    "validation_year": int(pd.to_datetime(X_validation["purchase_date"]).dt.year.iloc[0]),
                    "fold": fold_number,
                    **metrics,
                    "inner_best_mae": float(-study.best_value),
                    "optuna_trials": int(trial_count),
                    "best_params": json.dumps(study.best_params, sort_keys=True),
                })
    return pd.DataFrame(output_rows)


def select_model(results: pd.DataFrame) -> pd.DataFrame:
    if results.empty:
        raise ValueError("No chronological regression results were produced.")
    summary = (
        results.groupby(["feature_set", "model"], as_index=False)
        .agg(
            mean_mae=("MAE", "mean"),
            std_mae=("MAE", "std"),
            mean_rmse=("RMSE", "mean"),
            mean_r2=("R2", "mean"),
            validation_returners=("n_validation_returners", "sum"),
            validation_years=("validation_year", "nunique"),
            optuna_trials=("optuna_trials", "max"),
        )
        .sort_values(["mean_mae", "mean_rmse"], kind="stable")
    )
    return summary.reset_index(drop=True)


def train_final_model(
    config: dict,
    X: pd.DataFrame,
    y: pd.Series,
    model_name: str | None = None,
    feature_set: str | None = None,
    n_trials: int | None = None,
):
    settings = config["regression"]
    model_name = model_name or settings.get("selected_model", "ridge")
    feature_set = feature_set or settings.get("feature_set", "without_current_basket")

    # Do not train on labels whose 90-day outcome would not be mature by test start.
    test_path = Path(config["data"]["test_path"])
    root = Path(config.get("project_root", "."))
    test_file = (root / test_path).resolve()
    test_start = None
    if test_file.exists():
        test_dates = pd.to_datetime(
            pd.read_csv(test_file, usecols=["purchase_date"])["purchase_date"],
            errors="coerce",
        )
        test_start = test_dates.min()
    if test_start is not None and pd.notna(test_start):
        cutoff = pd.Timestamp(test_start) - pd.Timedelta(days=int(config["yearly_cv"]["gap_days"]))
        dates = pd.to_datetime(X["purchase_date"], errors="coerce")
        eligible_dates = dates.lt(cutoff)
        X_fit = X.loc[eligible_dates].reset_index(drop=True)
        y_fit = y.loc[eligible_dates].reset_index(drop=True)
    else:
        cutoff = None
        X_fit, y_fit = X.reset_index(drop=True), y.reset_index(drop=True)

    pipeline = build_regression_pipeline(config, model_name, feature_set)
    inner_cv = _inner_splitter(config)
    best_pipeline, study = tune_pipeline(
        pipeline=pipeline,
        X=X_fit,
        y=y_fit,
        cv=inner_cv,
        scorer=get_scorer("neg_mean_absolute_error"),
        search_space=_search_spaces(config, model_name),
        n_trials=int(n_trials or settings.get("n_trials", 5)),
        random_state=int(config["preprocessing"].get("random_state", 42)) + 1000,
        n_jobs=1,
    )
    best_pipeline.fit(X_fit, y_fit)
    fitted_model = best_pipeline.named_steps["model"]
    return best_pipeline, {
        "selected_model": model_name,
        "feature_set": feature_set,
        "best_params": study.best_params,
        "final_tuning_mae_cv": float(-study.best_value),
        "training_purchase_rows": int(len(X_fit)),
        "labelled_returners": int(y_fit.notna().sum()),
        "latest_training_date": str(pd.to_datetime(X_fit["purchase_date"]).max().date()),
        "label_maturity_cutoff": str(cutoff.date()) if cutoff is not None else None,
        "preprocessor_fit_rows": int(fitted_model.n_training_purchases_),
        "regression_fit_rows": int(fitted_model.n_labelled_returners_),
    }


def predict_returning_customers(
    pipeline, X: pd.DataFrame, ids: pd.Series, decisions: pd.DataFrame,
    id_column="ID", return_column=RETURN_TARGET,
):
    if id_column not in decisions or return_column not in decisions:
        raise KeyError(f"Classification file must contain {id_column} and {return_column}.")
    if ids.isna().any() or ids.duplicated().any():
        raise ValueError("Input purchase IDs must be unique and non-missing.")
    if decisions[id_column].isna().any() or decisions[id_column].duplicated().any():
        raise ValueError("Classification decisions must contain unique, non-missing IDs.")
    if set(decisions[id_column]) != set(ids):
        raise ValueError("Classification decisions must contain exactly the IDs in the prediction input.")
    if not decisions[return_column].isin([0, 1]).all():
        raise ValueError("Classification decisions must be binary (0/1).")

    flags = decisions.set_index(id_column)[return_column].reindex(ids).to_numpy()
    mask = flags == 1
    if not mask.any():
        return pd.DataFrame(columns=[id_column, return_column, SPEND_TARGET])

    predictions = pipeline.predict(X.loc[mask].reset_index(drop=True))
    output = pd.DataFrame({
        id_column: ids.loc[mask].to_numpy(),
        return_column: 1,
        SPEND_TARGET: np.maximum(predictions, 0),
    })
    return output


def predict_single_purchase(pipeline, raw_purchase: pd.DataFrame, config: dict, repeat_decision: int):
    """Return the conditional spend estimate for one new purchase.

    This is the integration point for the team's client interface: the
    classification component supplies its binary decision, and regression is
    only executed when that decision is positive.
    """
    if len(raw_purchase) != 1:
        raise ValueError("The client interface must pass exactly one purchase row.")
    if repeat_decision not in (0, 1):
        raise ValueError("repeat_decision must be a binary classification decision (0/1).")

    id_column = config["diagnostics"].get("id_column", "ID")
    if id_column not in raw_purchase.columns:
        raise KeyError(f"The purchase input must contain '{id_column}'.")

    purchase_id = raw_purchase[id_column].iloc[0]
    if repeat_decision == 0:
        return {
            id_column: purchase_id,
            RETURN_TARGET: 0,
            SPEND_TARGET: None,
        }

    X, _ = prepare_prediction_data(raw_purchase, config)
    spend = float(pipeline.predict(X)[0])
    return {
        id_column: purchase_id,
        RETURN_TARGET: 1,
        SPEND_TARGET: max(spend, 0.0),
    }


def run_evaluation(
    config_path: Path,
    trials: int | None = None,
    model_names: list[str] | None = None,
    feature_sets: list[str] | None = None,
):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    config = _read_config(config_path)
    root = config_path.parent
    raw = pd.read_csv(root / config["data"]["train_path"])
    X, y, _ = prepare_training_data(raw, config)
    results = evaluate_models(
        config, X, y, n_trials=trials,
        model_names=model_names, feature_sets=feature_sets,
    )
    summary = select_model(results)

    results_dir = root / config["regression"]["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)
    if model_names is not None or feature_sets is not None:
        suffix = "_".join([*(model_names or ["all"]), *(feature_sets or ["all-features"])])
        results.to_csv(results_dir / f"regression_cv_{suffix}.csv", index=False)
        summary.to_csv(results_dir / f"regression_comparison_{suffix}.csv", index=False)
    else:
        results.to_csv(results_dir / "regression_nested_cv.csv", index=False)
        summary.to_csv(results_dir / "regression_model_comparison.csv", index=False)
    best = summary.iloc[0]
    selection = {
        "selected_model": str(best["model"]),
        "feature_set": str(best["feature_set"]),
        "selection_metric": "mean chronological MAE",
        "mean_validation_mae": float(best["mean_mae"]),
        "mean_validation_rmse": float(best["mean_rmse"]),
        "mean_validation_r2": float(best["mean_r2"]),
        "validation_years": int(best["validation_years"]),
    }
    if model_names is None and feature_sets is None:
        with (results_dir / "regression_model_selection.yaml").open("w", encoding="utf-8") as file:
            yaml.safe_dump(selection, file, sort_keys=False, allow_unicode=True)
    print("Nested chronological validation by model and year:")
    print(results.drop(columns="best_params").round(3).to_string(index=False))
    print("\nModel summary (lower MAE is better):")
    print(summary.round(3).to_string(index=False))
    return results, summary


def run_training(config_path: Path, model_name: str | None = None, feature_set: str | None = None, trials: int | None = None):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    config = _read_config(config_path)
    root = config_path.parent
    config["project_root"] = str(root)
    raw = pd.read_csv(root / config["data"]["train_path"])
    X, y, _ = prepare_training_data(raw, config)
    selection_path = root / config["regression"]["results_dir"] / "regression_model_selection.yaml"
    selection = _read_config(selection_path) if selection_path.exists() else {}
    selected_name = model_name or selection.get("selected_model") or config["regression"].get("selected_model", "ridge")
    selected_features = feature_set or selection.get("feature_set") or config["regression"].get("feature_set", "without_current_basket")
    pipeline, metadata = train_final_model(
        config, X, y, selected_name, selected_features, n_trials=trials
    )

    model_path = root / config["regression"]["model_path"]
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipeline, **metadata}, model_path)
    print(f"Saved conditional spend model to {model_path}")
    print(metadata)
    return model_path


def run_prediction(config_path: Path, input_path: Path, classification_path: Path,
                   output_path: Path | None = None, model_path: Path | None = None):
    config = _read_config(config_path)
    root = config_path.parent
    model_path = model_path or (root / config["regression"]["model_path"])
    artifact = joblib.load(model_path)
    raw = pd.read_csv(input_path)
    if "ID" not in raw:
        raise KeyError("Prediction input must contain ID.")
    original_ids = raw["ID"].copy()
    X, _ = prepare_prediction_data(raw, config)
    decisions = pd.read_csv(classification_path)
    output = predict_returning_customers(
        artifact["pipeline"], X, original_ids.reset_index(drop=True), decisions,
        id_column=config["diagnostics"].get("id_column", "ID"),
        return_column=config["data"].get("classification_target", RETURN_TARGET),
    )
    output_path = output_path or (root / config["regression"]["output_path"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    print(f"Saved {len(output)} conditional spend predictions to {output_path}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("evaluate", "train", "predict"))
    parser.add_argument("--config", type=Path, default=Path("config_regression.yaml"))
    parser.add_argument("--trials", type=int, help="Override Optuna trials per model and outer fold.")
    parser.add_argument("--model-name", choices=("ridge", "decision_tree", "random_forest", "gradient_boosting"))
    parser.add_argument("--feature-set", choices=("all_predictors", "without_current_basket", "shared_annual_imputation"))
    parser.add_argument("--input", type=Path, help="Raw purchase CSV for batch prediction.")
    parser.add_argument("--classification", type=Path, help="Classifier decisions for every input ID.")
    parser.add_argument("--output", type=Path, help="Output CSV for conditional spend predictions.")
    parser.add_argument("--model", type=Path, help="Override saved regression model path.")
    args = parser.parse_args()

    if args.command == "evaluate":
        run_evaluation(
            args.config,
            args.trials,
            model_names=[args.model_name] if args.model_name else None,
            feature_sets=[args.feature_set] if args.feature_set else None,
        )
    elif args.command == "train":
        run_training(args.config, args.model_name, args.feature_set, args.trials)
    else:
        if args.input is None or args.classification is None:
            parser.error("predict requires --input and --classification.")
        run_prediction(args.config, args.input, args.classification, args.output, args.model)


if __name__ == "__main__":
    # Ensure joblib artifacts written through `python -m src.regression` can
    # also be loaded later from an ordinary `import src.regression` process.
    import sys
    sys.modules["src.regression"] = sys.modules["__main__"]
    ConditionalSpendRegressor.__module__ = "src.regression"
    ReturnerOnlyYearlySplit.__module__ = "src.regression"
    main()
