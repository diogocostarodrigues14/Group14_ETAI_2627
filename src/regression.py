"""Conditional 90-day spend modelling using the shared purchase pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import optuna
import pandas as pd
import yaml
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_selection import SelectorMixin
from sklearn.linear_model import Lasso, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src.data import load_data
from src.evaluate_yearly import cross_validate_pipeline
from src.preprocessing import prepare_purchases
from src.regression_preprocessing import build_regression_preprocessor
from src.temporal_split import YearlyExpandingWindowSplit
from src.tuning_yearly import nested_cross_validate, tune_pipeline

SPEND_TARGET = "spend_next_90d"
RETURN_TARGET = "repeat_purchase_90d"
DEFAULT_FEATURE_SET = "group_numeric_29"


def _labelled_rows(y):
    spend = np.asarray(y, dtype=float)
    return np.isfinite(spend) & (spend >= 0)


class SpendVoteSelector(SelectorMixin, BaseEstimator):
    """Vote on spend using only labelled returners in the current training fold."""

    def __init__(self, min_votes=2, random_state=42):
        self.min_votes = min_votes
        self.random_state = random_state

    def fit(self, X, y):
        if self.min_votes not in (1, 2, 3):
            raise ValueError("min_votes must be 1, 2 or 3.")
        mask = _labelled_rows(y)
        X_fit = np.asarray(X, dtype=float)[mask]
        spend = np.asarray(y, dtype=float)[mask]
        self.n_features_in_ = X_fit.shape[1]
        self.n_labelled_returners_ = len(spend)
        if len(spend) < 2:
            raise ValueError("At least two labelled returners are required for feature selection.")

        forest = RandomForestRegressor(
            n_estimators=48, min_samples_leaf=15, max_features=0.7,
            random_state=self.random_state,
        ).fit(X_fit, spend)
        booster = GradientBoostingRegressor(
            loss="absolute_error", n_estimators=40, max_depth=2,
            min_samples_leaf=15, random_state=self.random_state,
        ).fit(X_fit, spend)
        # Standardise only for this vote so the penalty is independent of euros
        # and of differences in the spread of the candidate features.
        z_spend = StandardScaler().fit_transform(spend[:, None]).ravel()
        lasso = Lasso(alpha=0.02, max_iter=5000).fit(StandardScaler().fit_transform(X_fit), z_spend)
        self.votes_ = np.sum([
            forest.feature_importances_ > forest.feature_importances_.mean(),
            booster.feature_importances_ > booster.feature_importances_.mean(),
            np.abs(lasso.coef_) > 1e-8,
        ], axis=0)
        self.support_ = self.votes_ >= self.min_votes
        if not self.support_.any():
            self.support_[self.votes_.argmax()] = True
        return self

    def _get_support_mask(self):
        return self.support_


class ConditionalSpendRegressor(RegressorMixin, BaseEstimator):
    """Fit on observed returner spend after shared preprocessing on all purchases."""

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        mask = _labelled_rows(y)
        if mask.sum() < 2:
            raise ValueError("At least two returning purchases with observed spend are required.")
        self.estimator_ = clone(self.estimator).fit(np.asarray(X)[mask], np.asarray(y)[mask])
        self.n_training_purchases_ = len(X)
        self.n_labelled_returners_ = int(mask.sum())
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        return np.maximum(self.estimator_.predict(np.asarray(X)), 0.0)


class ReturnerOnlyYearlySplit(YearlyExpandingWindowSplit):
    """Keep the classifier's training window and score only labelled returners."""

    def __init__(self, date_column="purchase_date", initial_train_years=2,
                 gap_days=90, exclude_partial_year=True):
        super().__init__(date_column, initial_train_years, gap_days)
        self.exclude_partial_year = exclude_partial_year

    def _validation_years(self, dates):
        years = super()._validation_years(dates)
        last = dates.max()
        if self.exclude_partial_year and last < pd.Timestamp(last.year, 12, 31):
            years = [year for year in years if year != last.year]
        return years

    def split(self, X, y=None, groups=None):
        labelled = _labelled_rows(y) if y is not None else None
        for train, valid in super().split(X, y, groups):
            if labelled is not None:
                valid = valid[labelled[valid]]
            if len(valid):
                yield train, valid

    def get_n_splits(self, X=None, y=None, groups=None):
        return sum(1 for _ in self.split(X, y, groups))


def load_regression_config(path: Path) -> dict:
    """Load one source of truth for both tasks' data and preprocessing."""
    path = Path(path).resolve()
    task = yaml.safe_load(path.read_text(encoding="utf-8"))
    shared = yaml.safe_load((path.parent / task["shared_config"]).read_text(encoding="utf-8"))
    data = shared["data"].copy()
    data["classification_target"] = data["target"]
    data["target"] = SPEND_TARGET
    data["drop_columns"] = [
        *[c for c in data.get("drop_columns", []) if c != SPEND_TARGET],
        data["classification_target"],
    ]
    prep = shared["preprocessing"]
    # The classifier's historical return rate needs a binary label. It cannot
    # be constructed from the conditional spend target passed to this pipeline.
    prep["numeric_features"] = [
        col for col in prep["numeric_features"] if col != "customer_repurchase_rate_90d"
    ]
    prep["imputation_strategies"].pop("customer_repurchase_rate_90d", None)
    prep["feature_sets"] = {
        **task.get("feature_sets", {}),
        DEFAULT_FEATURE_SET: {"numeric": prep["numeric_features"]},
    }
    return {
        **task,
        "project_root": path.parent,
        "data": data,
        "diagnostics": shared["diagnostics"],
        "preprocessing": prep,
        "yearly_cv": shared["yearly_cv"],
        "cv": shared["cv"],
    }


def _config_for_features(config, feature_sets):
    """Only the optional older experiments need raw 30/180-day history columns."""
    specs = config["preprocessing"]["feature_sets"]
    unknown = set(feature_sets) - specs.keys()
    if unknown:
        raise ValueError(f"Unknown regression feature sets {sorted(unknown)}. Choose from {sorted(specs)}.")
    if set(feature_sets) == {DEFAULT_FEATURE_SET}:
        return config
    required = {col for name in feature_sets for col in specs[name]["numeric"]}
    diagnostics = config["diagnostics"]
    dropped = [c for c in diagnostics.get("redundant_columns", []) if c not in required]
    return {**config, "diagnostics": {**diagnostics, "redundant_columns": dropped}}


def prepare_training_data(raw: pd.DataFrame, config: dict, feature_sets=None):
    feature_sets = feature_sets or [config["regression"]["feature_set"]]
    config = _config_for_features(config, feature_sets)
    X, y, frame, _ = prepare_purchases(raw, config, training=True)
    return_target = config["data"]["classification_target"]
    if y is None or return_target not in frame:
        raise KeyError("Training data must contain both regression and return targets.")
    spend = pd.to_numeric(y, errors="coerce")
    returning = pd.to_numeric(frame[return_target], errors="coerce").eq(1)
    return X, spend.where(returning & _labelled_rows(spend)), frame


def prepare_prediction_data(raw: pd.DataFrame, config: dict, feature_set=None):
    feature_set = feature_set or config["regression"]["feature_set"]
    config = _config_for_features(config, [feature_set])
    # Cleaning sorts by date. Preserve input order for batch and single-row callers.
    raw = raw.assign(__prediction_order=np.arange(len(raw)))
    X, _, frame, _ = prepare_purchases(raw, config, training=False)
    order = frame["__prediction_order"].argsort().to_numpy()
    return tuple(
        df.iloc[order].drop(columns="__prediction_order").reset_index(drop=True)
        for df in (X, frame)
    )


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


def build_regression_pipeline(config: dict, model_name=None, feature_set=None, memory=None):
    settings = config["regression"]
    model_name = model_name or settings["selected_model"]
    feature_set = feature_set or settings["feature_set"]
    prep = build_regression_preprocessor(config["preprocessing"], feature_set)
    models = make_regression_models(config["preprocessing"].get("random_state", 42))
    models["dummy"] = DummyRegressor(strategy="median")
    steps = [("prep", prep)]
    selection = config["feature_selection"]
    if selection["enabled"] and model_name != "dummy":
        steps.append(("select", SpendVoteSelector(
            min_votes=selection["min_votes"], random_state=selection["random_state"],
        )))
    steps.append(("model", ConditionalSpendRegressor(models[model_name])))
    return Pipeline(steps, memory=memory)


def feature_report(pipeline):
    columns = pipeline.named_steps["prep"].named_steps["transformacoes"]
    names = columns.get_feature_names_out()
    selector = pipeline.named_steps.get("select")
    return pd.DataFrame({
        "feature": names,
        "votes": selector.votes_ if selector else None,
        "selected": selector.get_support() if selector else True,
    })


def _search_spaces(config: dict, model_name: str) -> dict:
    space = dict(config["tuning"]["search_spaces"][model_name])
    selection = config["feature_selection"]
    if selection["enabled"]:
        space.update(selection.get("search_space", {}))
    return space


def _splitter(config: dict, *, inner=False):
    cv = config["yearly_cv"]
    return ReturnerOnlyYearlySplit(
        date_column=cv["date_column"],
        initial_train_years=cv["inner_initial_train_years" if inner else "initial_train_years"],
        gap_days=cv["gap_days"],
        # The 90-day gap truncates the latest inner year. Its remaining labels
        # are mature and needed for tuning the first two-year training window.
        exclude_partial_year=not inner,
    )


def _negative_mae(estimator, X, y):
    # The shared CV helpers also request training scores. Training contains
    # purchases without a label, while validation already filters those rows.
    mask = _labelled_rows(y)
    return -mean_absolute_error(np.asarray(y)[mask], estimator.predict(X.iloc[mask]))


def _score_regression(y_true, prediction) -> dict:
    return {
        "MAE": float(mean_absolute_error(y_true, prediction)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, prediction))),
        "R2": float(r2_score(y_true, prediction)) if len(y_true) > 1 else float("nan"),
        "n_validation_returners": int(len(y_true)),
    }


def validate_pipeline(config, pipeline, X, y, model_name, *, tuned=False, trials=None):
    """Use main_teste2's default or nested evaluation, scoring spend in euros."""
    cv = _splitter(config)
    folds = list(cv.split(X, y))
    if not folds:
        raise ValueError("No complete validation years with observed spend.")
    tuning = config["tuning"]
    scorers = {"neg_mae": _negative_mae}
    n_jobs = config["cv"].get("n_jobs", 1)
    space = {}
    if tuned:
        space = _search_spaces(config, model_name)
        scores, oof = nested_cross_validate(
            pipeline, X, y, cv, _splitter(config, inner=True), scorers, "neg_mae",
            space, trials or tuning["n_trials"], tuning["random_state"], n_jobs,
        )
    else:
        scores, oof = cross_validate_pipeline(pipeline, X, y, cv, scorers, "neg_mae", n_jobs)

    params = scores[list(space)].to_dict("records") if tuned else [{} for _ in folds]
    rows = []
    for i, (_, valid) in enumerate(folds):
        if not np.isfinite(oof[valid]).all():
            raise ValueError("Missing or invalid validation predictions.")
        row = {
            "fold": i + 1,
            "validation_year": int(X[cv.date_column].iloc[valid[0]].year),
            "train_mae": -scores.at[i, "train"],
            **_score_regression(y.iloc[valid], oof[valid]),
            "optuna_trials": (trials or tuning["n_trials"]) if tuned else 0,
            "inner_best_mae": -scores.at[i, "inner_best"] if tuned else np.nan,
            "best_params": json.dumps(params[i], sort_keys=True),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def evaluate_models(config, X, y, n_trials=None, model_names=None, feature_sets=None):
    """Compare model families on the same spend candidates and yearly folds."""
    model_names = model_names or list(make_regression_models(config["preprocessing"]["random_state"]))
    feature_sets = feature_sets or [config["regression"]["feature_set"]]
    results = []
    with TemporaryDirectory(prefix="spend_cv_") as cache:
        for name in model_names:
            for features in feature_sets:
                pipeline = build_regression_pipeline(config, name, features, memory=cache)
                scores = validate_pipeline(
                    config, pipeline, X, y, name,
                    tuned=config["tuning"]["enabled"], trials=n_trials,
                )
                results.append(scores.assign(model=name, feature_set=features))
    return pd.concat(results, ignore_index=True)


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
    feature_set = feature_set or settings["feature_set"]

    # Do not train on labels whose 90-day outcome would not be mature by test start.
    date_column = config["yearly_cv"]["date_column"]
    test_path = Path(config["data"]["test_path"])
    root = Path(config.get("project_root", "."))
    test_file = (root / test_path).resolve()
    test_start = None
    if test_file.exists():
        test_dates = pd.to_datetime(
            pd.read_csv(test_file, usecols=[date_column])[date_column],
            errors="coerce",
        )
        test_start = test_dates.min()
    if test_start is not None and pd.notna(test_start):
        cutoff = pd.Timestamp(test_start) - pd.Timedelta(days=int(config["yearly_cv"]["gap_days"]))
        dates = pd.to_datetime(X[date_column], errors="coerce")
        eligible_dates = dates.lt(cutoff)
        X_fit = X.loc[eligible_dates].reset_index(drop=True)
        y_fit = y.loc[eligible_dates].reset_index(drop=True)
    else:
        cutoff = None
        X_fit, y_fit = X.reset_index(drop=True), y.reset_index(drop=True)

    tuning = config["tuning"]
    with TemporaryDirectory(prefix="spend_final_") as cache:
        pipeline = build_regression_pipeline(config, model_name, feature_set, memory=cache)
        study = None
        if tuning["enabled"]:
            pipeline, study = tune_pipeline(
                pipeline, X_fit, y_fit, _splitter(config, inner=True), _negative_mae,
                _search_spaces(config, model_name), n_trials or tuning["n_trials"],
                tuning["random_state"], config["cv"].get("n_jobs", 1),
            )
        pipeline.fit(X_fit, y_fit)
        pipeline.memory = None
        pipeline.feature_set_ = feature_set
    fitted_model = pipeline.named_steps["model"]
    report = feature_report(pipeline)
    return pipeline, {
        "selected_model": model_name,
        "feature_set": feature_set,
        "selected_features": report.loc[report.selected, "feature"].tolist(),
        "best_params": study.best_params if study else {},
        "final_tuning_mae_cv": -study.best_value if study else None,
        "training_purchase_rows": int(len(X_fit)),
        "labelled_returners": int(y_fit.notna().sum()),
        "latest_training_date": str(pd.to_datetime(X_fit[date_column]).max().date()),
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

    X, _ = prepare_prediction_data(raw_purchase, config, getattr(pipeline, "feature_set_", None))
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
    config = load_regression_config(config_path)
    root = config["project_root"]
    raw = load_data(root / config["data"]["train_path"])
    X, y, _ = prepare_training_data(raw, config, feature_sets)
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
    print("Chronological validation by model and year")
    print(results.drop(columns="best_params").round(3).to_string(index=False))
    print("\nModel summary (lower MAE is better):")
    print(summary.round(3).to_string(index=False))
    return results, summary


def model_choice(config, model_name=None, feature_set=None):
    settings = config["regression"]
    path = config["project_root"] / settings["results_dir"] / "regression_model_selection.yaml"
    selection = {}
    if settings.get("use_evaluation_selection", False) and path.exists():
        selection = yaml.safe_load(path.read_text(encoding="utf-8"))
    return (
        model_name or selection.get("selected_model") or settings["selected_model"],
        feature_set or selection.get("feature_set") or settings["feature_set"],
    )


def set_model_output_paths(config, name, *, no_tuning=False):
    """Keep the configured model and its reports when training another family."""
    settings = config["regression"]
    if no_tuning:
        config["tuning"]["enabled"] = False
        name = f"{name}_default"
    if name != settings["selected_model"]:
        model = Path(settings["model_path"])
        settings["model_path"] = str(model.with_stem(f"{model.stem}_{name}"))
        folder = Path(settings["results_dir"]) / name
        settings["results_dir"] = str(folder)
        settings["output_path"] = str(folder / Path(settings["output_path"]).name)


def run_training(
    config_path: Path, model_name: str | None = None,
    feature_set: str | None = None, trials: int | None = None, *, no_tuning=False,
):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    config = load_regression_config(config_path)
    root = config["project_root"]
    selected_name, selected_features = model_choice(config, model_name, feature_set)
    set_model_output_paths(config, selected_name, no_tuning=no_tuning)
    raw = load_data(root / config["data"]["train_path"])
    X, y, _ = prepare_training_data(raw, config, [selected_features])
    pipeline, metadata = train_final_model(
        config, X, y, selected_name, selected_features, n_trials=trials
    )

    return save_model(config, pipeline, metadata)


def save_model(config, pipeline, metadata):
    settings = config["regression"]
    root = config["project_root"]
    results_dir = root / settings["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)
    feature_report(pipeline).to_csv(results_dir / "feature_selection.csv", index=False)
    model_path = root / settings["model_path"]
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipeline, **metadata}, model_path)
    print(f"Saved conditional spend model to {model_path}")
    print(f"Fitted on {metadata['labelled_returners']} labelled returners. Parameters {metadata['best_params']}")
    print(f"Selected {len(metadata['selected_features'])} inputs")
    for feature in metadata["selected_features"]:
        print(f"  {feature}")
    return model_path


def run_prediction(config_path: Path, input_path: Path, classification_path: Path,
                   output_path: Path | None = None, model_path: Path | None = None):
    config = load_regression_config(config_path)
    root = config["project_root"]
    model_path = model_path or (root / config["regression"]["model_path"])
    artifact = joblib.load(model_path)
    raw = load_data(input_path)
    id_column = config["diagnostics"].get("id_column", "ID")
    X, frame = prepare_prediction_data(raw, config, artifact["feature_set"])
    decisions = pd.read_csv(classification_path)
    output = predict_returning_customers(
        artifact["pipeline"], X, frame[id_column], decisions,
        id_column=config["diagnostics"].get("id_column", "ID"),
        return_column=config["data"].get("classification_target", RETURN_TARGET),
    )
    output_path = output_path or (root / config["regression"]["output_path"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    print(f"Saved {len(output)} conditional spend predictions to {output_path}")
    return output


if __name__ == "__main__":
    # Run the importable classes so joblib never serializes them as __main__.
    from regression_main import main
    main()
