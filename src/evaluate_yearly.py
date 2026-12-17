"""Evaluation helpers for yearly expanding-window cross-validation."""

import numpy as np
import pandas as pd
from sklearn.base import is_regressor
from sklearn.metrics import (
    fbeta_score,
    get_scorer,
    make_scorer,
)
from sklearn.model_selection import cross_validate


def build_scorers(metrics: list) -> dict:
    scorers = {}
    for name in metrics:
        if name.startswith("fbeta_"):
            scorers[name] = make_scorer(
                fbeta_score,
                beta=float(name.split("_", 1)[1]),
                zero_division=0,
            )
        else:
            scorers[name] = get_scorer(name)
    return scorers


def out_of_fold_predictions(pipeline, X):
    """Both tasks validate the same calendar windows but predict different quantities."""
    if is_regressor(pipeline):
        return pipeline.predict(X)
    return pipeline.predict_proba(X)[:, 1]


def cross_validate_pipeline(
    pipeline,
    X,
    y,
    cv,
    scorers: dict,
    selection_metric: str,
    n_jobs: int = 1,
):
    scores = cross_validate(
        pipeline,
        X,
        y,
        cv=cv,
        scoring=scorers,
        return_train_score=True,
        return_estimator=True,
        return_indices=True,
        n_jobs=n_jobs,
    )
    fold_scores = pd.DataFrame({
        "fold": range(1, cv.get_n_splits(X, y) + 1),
    })
    fold_scores["train"] = scores[f"train_{selection_metric}"]
    fold_scores["validation"] = scores[f"test_{selection_metric}"]
    fold_scores["gap"] = fold_scores["train"] - fold_scores["validation"]
    for name in scorers:
        fold_scores[name] = scores[f"test_{name}"]

    oof_predictions = np.full(len(X), np.nan)
    for model, val_indices in zip(
        scores["estimator"],
        scores["indices"]["test"],
    ):
        oof_predictions[val_indices] = out_of_fold_predictions(model, X.iloc[val_indices])
    return fold_scores, oof_predictions


def yearly_score_summary(fold_scores, metric, partial_year=None):
    complete_scores = fold_scores
    partial_score = None
    if partial_year is not None and "validation_year" in fold_scores.columns:
        complete_scores = fold_scores[
            fold_scores["validation_year"] != partial_year
        ]
        partial_scores = fold_scores[
            fold_scores["validation_year"] == partial_year
        ][metric]
        if not partial_scores.empty:
            partial_score = float(partial_scores.iloc[0])

    if complete_scores.empty:
        raise ValueError("No complete validation years are available.")

    return {
        "mean": float(complete_scores[metric].mean()),
        "std": float(complete_scores[metric].std(ddof=1)),
        "partial_score": partial_score,
    }


THRESHOLDS = [
    0.30, 0.35, 0.40, 0.425, 0.45, 0.475,
    0.50, 0.525, 0.55, 0.575, 0.60,
]
