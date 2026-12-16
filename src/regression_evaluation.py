"""Annual validation on purchases with observed return spend."""

import json
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.evaluate_yearly import cross_validate_pipeline
from src.regression import (
    REGRESSORS, _negative_mae, _search_spaces, _splitter, build_regression_pipeline,
)
from src.tuning_yearly import nested_cross_validate


def _score_regression(y_true, prediction) -> dict:
    return {
        "MAE": float(mean_absolute_error(y_true, prediction)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, prediction))),
        "R2": float(r2_score(y_true, prediction)) if len(y_true) > 1 else float("nan"),
        "n_validation_returners": int(len(y_true)),
    }


def validate_pipeline(config, pipeline, X, y, model_name, *, tuned=False, trials=None):
    """Use classification_main's default or nested evaluation, scoring spend in euros."""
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

    if not np.isfinite(scores[["train", "validation"]]).all().all():
        raise ValueError(f"Invalid training or validation MAE for {model_name}.")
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


def evaluate_models(config, X, y, *, model_names=None, stages=("configured",), trials=None):
    """Compare every requested stage on identical folds. Compute the median once."""
    names = model_names or list(REGRESSORS)
    features = config["regression"]["feature_set"]
    results = []
    with TemporaryDirectory(prefix="spend_cv_") as cache:
        for name in ["dummy", *names]:
            pipeline = build_regression_pipeline(config, name, memory=cache)
            for stage in (["baseline"] if name == "dummy" else stages):
                scores = validate_pipeline(
                    config, pipeline, X, y, name, tuned=stage == "tuned", trials=trials,
                )
                label = "median" if name == "dummy" else name
                print(f"{label} {stage} | Mean yearly MAE {scores.MAE.mean():.2f}", flush=True)
                results.append(scores.assign(model=label, feature_set=features, stage=stage))
    return pd.concat(results, ignore_index=True)


def select_model(results: pd.DataFrame) -> pd.DataFrame:
    if results.empty:
        raise ValueError("No chronological regression results were produced.")
    summary = (
        results.groupby(["feature_set", "model", "stage"], as_index=False)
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
