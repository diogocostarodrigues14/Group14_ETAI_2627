"""Optuna tuning and nested CV for yearly expanding-window splits."""

import numpy as np
import optuna
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import cross_val_score

from src.evaluate_yearly import out_of_fold_predictions, yearly_score_summary


def tune_pipeline(
    pipeline,
    X,
    y,
    cv,
    scorer,
    search_space: dict,
    n_trials: int,
    random_state: int,
    n_jobs: int = 1,
):
    # Peso de cada fold = nº de linhas de validação. Um ano parcial (ex.: 2025 com
    # 78 linhas, ou o último ano interno cortado pelo gap) pesa proporcionalmente
    # menos do que um ano completo. Mesma ordem dos folds do cross_val_score.
    fold_weights = np.array([len(val) for _, val in cv.split(X, y)], dtype=float)

    def objective(trial):
        params = {}
        for name, spec in search_space.items():
            if spec["type"] == "int":
                params[name] = trial.suggest_int(
                    name,
                    spec["low"],
                    spec["high"],
                    log=spec.get("log", False),
                )
            elif spec["type"] == "float":
                params[name] = trial.suggest_float(
                    name,
                    spec["low"],
                    spec["high"],
                    log=spec.get("log", False),
                )
            elif spec["type"] == "categorical":
                params[name] = trial.suggest_categorical(
                    name,
                    spec["choices"],
                )
            else:
                raise ValueError(
                    f"Unknown search-space type for {name}: {spec['type']}. "
                    "Options: int, float, categorical"
                )
        candidate = clone(pipeline).set_params(**params)
        scores = cross_val_score(
            candidate,
            X,
            y,
            cv=cv,
            scoring=scorer,
            n_jobs=n_jobs,
        )
        score_std = float(scores.std(ddof=1)) if len(scores) > 1 else None
        trial.set_user_attr("std", score_std)
        return float(np.average(scores, weights=fold_weights))

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=random_state),
    )
    study.optimize(objective, n_trials=n_trials)
    best_pipeline = clone(pipeline).set_params(**study.best_params)
    return best_pipeline, study


def nested_cross_validate(
    pipeline,
    X,
    y,
    outer_cv,
    inner_cv,
    scorers: dict,
    selection_metric: str,
    search_space: dict,
    n_trials: int,
    random_state: int,
    n_jobs: int = 1,
):
    rows = []
    oof_predictions = np.full(len(X), np.nan)
    for fold, (train_indices, val_indices) in enumerate(
        outer_cv.split(X, y),
        start=1,
    ):
        X_train, y_train = X.iloc[train_indices], y.iloc[train_indices]
        X_val, y_val = X.iloc[val_indices], y.iloc[val_indices]

        best_pipeline, study = tune_pipeline(
            pipeline,
            X_train,
            y_train,
            inner_cv,
            scorers[selection_metric],
            search_space,
            n_trials,
            random_state,
            n_jobs,
        )
        best_pipeline.fit(X_train, y_train)
        train_score = scorers[selection_metric](
            best_pipeline,
            X_train,
            y_train,
        )
        val_scores = {
            name: scorer(best_pipeline, X_val, y_val)
            for name, scorer in scorers.items()
        }
        oof_predictions[val_indices] = out_of_fold_predictions(best_pipeline, X_val)
        rows.append({
            "fold": fold,
            "train": train_score,
            "validation": val_scores[selection_metric],
            "gap": train_score - val_scores[selection_metric],
            **val_scores,
            "inner_best": study.best_value,
            **study.best_params,
        })
    return pd.DataFrame(rows), oof_predictions


def tuning_report(
    study,
    nested_scores: pd.DataFrame,
    selection_metric: str,
    top: int = 5,
    partial_year: int = None,
) -> str:
    trials = study.trials_dataframe(
        attrs=("number", "value", "params", "user_attrs")
    )
    trials = trials.rename(
        columns=lambda column: column.replace("params_", "").replace(
            "user_attrs_",
            "",
        )
    )
    trials = trials.rename(columns={
        "number": "trial",
        "value": f"mean {selection_metric}",
    })
    complete_outer_scores = nested_scores
    if partial_year is not None and "validation_year" in nested_scores.columns:
        complete_outer_scores = nested_scores[
            nested_scores["validation_year"] != partial_year
        ]
    inner = complete_outer_scores["inner_best"].mean()
    outer_summary = yearly_score_summary(
        nested_scores,
        "validation",
        partial_year,
    )
    optimism = inner - outer_summary["mean"]
    lines = [
        f"Tuning on the whole development set ({len(study.trials)} Optuna "
        f"trials, metric: {selection_metric})",
        f"Best hyperparameters: {study.best_params}",
        f"Best mean CV score:   {study.best_value:.3f}  "
        "(the maximum over all trials -- optimistic; folds weighted by validation rows)",
        "",
        f"Top {top} trials:",
        trials.sort_values(
            f"mean {selection_metric}",
            ascending=False,
        ).head(top).to_string(index=False, float_format=lambda value: f"{value:.3f}"),
        "",
        "Optimism check (nested CV):",
        f"  tuning score (inner_best), complete outer periods mean = {inner:.3f}",
        f"  honest outer score, complete years                 = "
        f"{outer_summary['mean']:.3f} ± {outer_summary['std']:.3f}",
    ]
    if outer_summary["partial_score"] is not None:
        lines.append(
            f"  partial year {partial_year} outer score               = "
            f"{outer_summary['partial_score']:.3f}"
        )
    lines.extend([
        f"  optimism on complete years = {optimism:+.3f}   -> report the honest one",
    ])
    return "\n".join(lines)
