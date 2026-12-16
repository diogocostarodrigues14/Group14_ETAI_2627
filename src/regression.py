"""Conditional 90-day spend modelling using the shared purchase pipeline."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_selection import SelectorMixin
from sklearn.linear_model import Lasso, Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src.preprocessing import prepare_purchases
from src.regression_preprocessing import build_regression_preprocessor
from src.temporal_split import YearlyExpandingWindowSplit
from src.tuning_yearly import tune_pipeline

SPEND_TARGET = "spend_next_90d"
RETURN_TARGET = "repeat_purchase_90d"
DEFAULT_FEATURE_SET = "group_numeric_29"
REGRESSORS = {
    "random_forest": RandomForestRegressor,
    "ridge": Ridge,
    "decision_tree": DecisionTreeRegressor,
    "gradient_boosting": GradientBoostingRegressor,
}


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
    settings = task["regression"]
    name = task["model"]["type"]
    if name not in REGRESSORS or name not in task["model"]["params"]:
        raise ValueError(f"Configure a supported model and its parameters for {name}.")
    for section in ("feature_selection", "tuning", "explain"):
        if not isinstance(task[section]["enabled"], bool):
            raise ValueError(f"{section}.enabled must be true or false.")
    if settings["feature_set"] != DEFAULT_FEATURE_SET or len(prep["numeric_features"]) != 29:
        raise ValueError("Expected group_numeric_29. Check the shared numeric feature list.")
    return {
        **task,
        "project_root": path.parent,
        "data": data,
        "diagnostics": shared["diagnostics"],
        "preprocessing": prep,
        "yearly_cv": shared["yearly_cv"],
        "cv": shared["cv"],
        "classifier_path": shared["output"]["model_path"],
    }


def prepare_training_data(raw: pd.DataFrame, config: dict):
    """Keep the entire shared frame and mask labels outside the spend population."""
    X, y, frame, _ = prepare_purchases(raw, config, training=True)
    return_target = config["data"]["classification_target"]
    if y is None or return_target not in frame:
        raise KeyError("Training data must contain both regression and return targets.")
    spend = pd.to_numeric(y, errors="coerce")
    returning = pd.to_numeric(frame[return_target], errors="coerce").eq(1)
    return X, spend.where(returning & _labelled_rows(spend)), frame


def prepare_prediction_data(raw: pd.DataFrame, config: dict):
    # Cleaning sorts by date. Preserve input order for batch and single-row callers.
    raw = raw.assign(__prediction_order=np.arange(len(raw)))
    X, _, frame, _ = prepare_purchases(raw, config, training=False)
    order = frame["__prediction_order"].argsort().to_numpy()
    return tuple(
        df.iloc[order].drop(columns="__prediction_order").reset_index(drop=True)
        for df in (X, frame)
    )


def build_regression_pipeline(config: dict, model_name=None, *, memory=None):
    model_name = model_name or config["model"]["type"]
    prep = build_regression_preprocessor(config["preprocessing"])
    if model_name == "dummy":
        estimator = DummyRegressor(strategy="median")
    else:
        estimator = REGRESSORS[model_name](**config["model"]["params"][model_name])
    steps = [("prep", prep)]
    selection = config["feature_selection"]
    if selection["enabled"] and model_name != "dummy":
        steps.append(("select", SpendVoteSelector(
            min_votes=selection["min_votes"], random_state=selection["random_state"],
        )))
    steps.append(("model", ConditionalSpendRegressor(estimator)))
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
        # are mature and can contribute to the inner score.
        exclude_partial_year=not inner,
    )


def _negative_mae(estimator, X, y):
    # The shared CV helpers also request training scores. Training contains
    # purchases without a label, while validation already filters those rows.
    mask = _labelled_rows(y)
    return -mean_absolute_error(np.asarray(y)[mask], estimator.predict(X.iloc[mask]))


def eligible_training_data(config, X, y):
    """Use only purchases whose spend window closes before the first test date."""
    date_column = config["yearly_cv"]["date_column"]
    test_file = config["project_root"] / config["data"]["test_path"]
    dates = pd.read_csv(test_file, usecols=[date_column])[date_column]
    test_dates = pd.to_datetime(dates, errors="coerce")
    if test_dates.empty or test_dates.isna().any():
        raise ValueError("Every test purchase needs a valid date for the label cutoff.")
    cutoff = test_dates.min() - pd.Timedelta(days=config["yearly_cv"]["gap_days"])
    eligible = X[date_column].lt(cutoff)
    if not eligible.any():
        raise ValueError("No purchases before the label maturity cutoff.")
    return X.loc[eligible].reset_index(drop=True), y.loc[eligible].reset_index(drop=True), cutoff


def _apply_saved_parameters(pipeline, record):
    """Restore estimator and voting settings without restoring fitted state."""
    estimator = pipeline["model"].estimator
    params = record.get("estimator_params")
    if not isinstance(params, dict) or set(params) != set(estimator.get_params(deep=False)):
        raise ValueError("Saved estimator parameters are incomplete or incompatible with this model.")
    estimator.set_params(**params)
    selector = pipeline.named_steps.get("select")
    votes = record.get("min_votes")
    if (selector is None) != (votes is None):
        raise ValueError("Saved feature selection differs from the current configuration.")
    if selector is not None:
        selector.set_params(
            min_votes=votes,
            random_state=record.get("selector_random_state", selector.random_state),
        )
    effective = pipeline.get_params()
    for key, value in record.get("best_params", {}).items():
        if key not in effective or effective[key] != value:
            raise ValueError(f"Optuna value for {key} conflicts with the saved settings.")


def train_final_model(config, X, y, model_name=None, *, stage=None, n_trials=None, saved=None):
    """Fit the requested stage on all mature purchases, retaining fit provenance."""
    settings = config["regression"]
    if saved is not None:
        if stage not in (None, "saved") or n_trials is not None:
            raise ValueError("Use saved parameters without a tuning stage or trial count.")
        if saved.get("feature_set") != settings["feature_set"]:
            raise ValueError("Saved feature set differs from the current configuration.")
        if model_name is not None and model_name != saved.get("selected_model"):
            raise ValueError("Saved model differs from the requested model.")
        model_name, stage = saved["selected_model"], "saved"
    else:
        model_name = model_name or config["model"]["type"]
        stage = stage or ("tuned" if config["tuning"]["enabled"] else "configured")
        if stage not in ("configured", "tuned"):
            raise ValueError("Unknown regression stage.")
    if n_trials is not None and (stage != "tuned" or n_trials < 1):
        raise ValueError("A positive trial count requires the tuned stage.")
    X_fit, y_fit, cutoff = eligible_training_data(config, X, y)
    date_column = config["yearly_cv"]["date_column"]
    tuning = config["tuning"]
    with TemporaryDirectory(prefix="spend_final_") as cache:
        pipeline = build_regression_pipeline(config, model_name, memory=cache)
        study = None
        if saved is not None:
            _apply_saved_parameters(pipeline, saved)
        elif stage == "tuned":
            pipeline, study = tune_pipeline(
                pipeline, X_fit, y_fit, _splitter(config, inner=True), _negative_mae,
                _search_spaces(config, model_name), n_trials or tuning["n_trials"],
                tuning["random_state"], config["cv"].get("n_jobs", 1),
            )
        pipeline.fit(X_fit, y_fit)
        pipeline.memory = None
    fitted_model = pipeline.named_steps["model"]
    report = feature_report(pipeline)
    if study is not None:
        params = study.best_params
    elif saved is not None:
        params = saved.get("best_params", {})
    else:
        params = {f"model__estimator__{key}": value
                  for key, value in config["model"]["params"][model_name].items()}
        if "select" in pipeline.named_steps:
            params["select__min_votes"] = pipeline["select"].min_votes
    return pipeline, {
        "selected_model": model_name,
        "stage": stage,
        "feature_set": settings["feature_set"],
        "n_trials": len(study.trials) if study else 0,
        "estimator_params": fitted_model.estimator_.get_params(deep=False),
        "min_votes": pipeline["select"].min_votes if "select" in pipeline.named_steps else None,
        "selector_random_state": pipeline["select"].random_state if "select" in pipeline.named_steps else None,
        "selected_features": report.loc[report.selected, "feature"].tolist(),
        "best_params": params,
        "final_tuning_mae_cv": -study.best_value if study else None,
        "training_purchase_rows": int(len(X_fit)),
        "labelled_returners": int(y_fit.notna().sum()),
        "latest_training_date": str(pd.to_datetime(X_fit[date_column]).max().date()),
        "label_maturity_cutoff": str(cutoff.date()),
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
    if not np.isfinite(predictions).all():
        raise ValueError("Non-finite spend prediction.")
    output = pd.DataFrame({
        id_column: ids.loc[mask].to_numpy(),
        return_column: 1,
        SPEND_TARGET: np.maximum(predictions, 0),
    })
    return output


def predict_single_purchase(pipeline, raw_purchase: pd.DataFrame, config: dict, repeat_decision: int):
    """Return the conditional spend estimate for one new purchase.

    A negative classification skips the regression pipeline.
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
    if not np.isfinite(spend):
        raise ValueError("Non-finite spend prediction.")
    return {
        id_column: purchase_id,
        RETURN_TARGET: 1,
        SPEND_TARGET: max(spend, 0.0),
    }


def save_model(model_path: Path, pipeline, metadata: dict):
    """Serialize the fitted pipeline and verify that it can be reloaded."""
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipeline, **metadata}, model_path, compress=3)
    return joblib.load(model_path)


def predict_batch(config, pipeline, raw, decisions):
    """Score only returners in the original purchase order."""
    X, frame = prepare_prediction_data(raw, config)
    id_column = config["diagnostics"].get("id_column", "ID")
    return predict_returning_customers(
        pipeline, X, frame[id_column], decisions, id_column=id_column,
        return_column=config["data"]["classification_target"],
    )
