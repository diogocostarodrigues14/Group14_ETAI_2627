"""Evaluation helpers for yearly expanding-window cross-validation."""

import numpy as np
import pandas as pd
from sklearn.base import is_regressor
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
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


def threshold_scores_by_year(
    y_true,
    probabilities,
    dates,
    thresholds=None,
):
    if thresholds is None:
        thresholds = THRESHOLDS

    y = np.asarray(y_true)
    proba = np.asarray(probabilities, dtype=float)
    date_values = pd.to_datetime(pd.Series(dates), errors="coerce")
    years = date_values.dt.year.to_numpy()
    valid = np.isfinite(proba) & pd.notna(y) & pd.notna(years)
    if not valid.any():
        raise ValueError("No out-of-fold probabilities are available for threshold analysis.")

    y = y[valid].astype(int)
    proba = proba[valid]
    years = years[valid].astype(int)
    latest_date = date_values.dropna().max()
    partial_year = (
        int(latest_date.year)
        if latest_date.month < 12
        else None
    )
    rows = []

    for threshold in thresholds:
        predictions = (proba >= threshold).astype(int)
        row = {
            "threshold": float(threshold),
            "oof_f1": f1_score(y, predictions, zero_division=0),
        }
        annual_f1 = []
        annual_scores = {}
        for year in sorted(np.unique(years)):
            year_mask = years == year
            score = f1_score(
                y[year_mask],
                predictions[year_mask],
                zero_division=0,
            )
            row[f"f1_{year}"] = score
            annual_f1.append(score)
            annual_scores[year] = score
        row["mean_year_f1"] = float(np.mean(annual_f1))
        complete_year_f1 = [
            score
            for year, score in annual_scores.items()
            if year != partial_year
        ]
        row["mean_complete_year_f1"] = (
            float(np.mean(complete_year_f1))
            if complete_year_f1
            else np.nan
        )
        row["f1_partial_year"] = (
            annual_scores.get(partial_year, np.nan)
            if partial_year is not None
            else np.nan
        )
        rows.append(row)

    result = pd.DataFrame(rows)
    result.attrs["partial_year"] = partial_year
    return result


def select_threshold_by_oof_f1(threshold_scores):
    if threshold_scores.empty:
        raise ValueError("Cannot select a threshold from an empty score table.")
    return threshold_scores.sort_values(
        ["oof_f1", "threshold"],
        ascending=[False, True],
    ).iloc[0]


def oof_classification_report(y_true, oof_proba, threshold: float = 0.5) -> str:
    """Confusion matrix and classification report of the out-of-fold predictions."""
    y_true = np.asarray(y_true)
    oof_proba = np.asarray(oof_proba, dtype=float)
    valid_oof = np.isfinite(oof_proba)
    y_true = y_true[valid_oof]
    y_pred = (oof_proba[valid_oof] >= threshold).astype(int)
    cm = pd.DataFrame(confusion_matrix(y_true, y_pred, labels=[0, 1]), index=["true 0", "true 1"],
                      columns=["predicted 0", "predicted 1"])
    return (f"Out-of-fold predictions, development set (threshold {threshold}, n={len(y_true)}):\n\n"
            f"{cm.to_string()}\n\n{classification_report(y_true, y_pred, zero_division=0)}")
