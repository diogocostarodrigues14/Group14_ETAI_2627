"""Optuna tuning and nested CV for yearly expanding-window splits."""

import numpy as np
import optuna
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.metrics import f1_score
from sklearn.model_selection import cross_val_score

from src.evaluate_yearly import THRESHOLDS, out_of_fold_predictions, yearly_score_summary


def _inner_probabilities(pipeline, X, y, cv, n_jobs=1):
    """Probabilidades out-of-fold de `cv`: cada linha de validação prevista por um modelo dos anos anteriores."""
    def fit_predict(train, val):
        model = clone(pipeline).fit(X.iloc[train], y.iloc[train])
        return val, model.predict_proba(X.iloc[val])[:, 1]

    proba = np.full(len(X), np.nan)
    for val, values in Parallel(n_jobs=n_jobs)(
        delayed(fit_predict)(train, val) for train, val in cv.split(X, y)
    ):
        proba[val] = values
    return proba


def best_threshold_f1(y, proba, thresholds=THRESHOLDS):
    """Threshold com melhor F1 nas linhas com probabilidade (empate -> o mais alto); devolve (threshold, F1)."""
    valid = np.isfinite(proba)
    y_valid = np.asarray(y)[valid].astype(int)
    scores = [
        f1_score(y_valid, (proba[valid] >= t).astype(int), zero_division=0)
        for t in thresholds
    ]
    # Empate no F1 -> o threshold mais alto (menos falsos positivos, mais precision).
    scores = np.asarray(scores)
    best = int(np.flatnonzero(scores == scores.max())[-1])
    return float(thresholds[best]), float(scores[best])


def choose_threshold(pipeline, X, y, cv, thresholds=THRESHOLDS):
    """Threshold com melhor F1 nas previsões out-of-fold de `cv`, só com X/y (dados de treino)."""
    return best_threshold_f1(y, _inner_probabilities(pipeline, X, y, cv), thresholds)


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
    tune_threshold: bool = False,
):
    # tune_threshold=True (classificação): a nota de cada trial é o F1 com o melhor threshold
    # nas previsões dos inner folds; o threshold fica no trial (user_attrs["threshold"]).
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
        if tune_threshold:
            proba = _inner_probabilities(candidate, X, y, cv, n_jobs)
            threshold, score = best_threshold_f1(y, proba)
            fold_f1 = [
                f1_score(y.iloc[val], (proba[val] >= threshold).astype(int), zero_division=0)
                for _, val in cv.split(X, y)
            ]
            trial.set_user_attr("threshold", threshold)
            trial.set_user_attr("std", float(np.std(fold_f1, ddof=1)) if len(fold_f1) > 1 else None)
            return score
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
    tune_threshold: bool = False,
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
            tune_threshold=tune_threshold,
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
        threshold_scores = {}
        if tune_threshold:
            # Hiperparâmetros e threshold escolhidos juntos nos inner folds deste split
            # (F1 com o melhor threshold); o ano outer só avalia.
            threshold, inner_f1 = study.best_trial.user_attrs["threshold"], study.best_value
            train_f1 = f1_score(y_train, (best_pipeline.predict_proba(X_train)[:, 1] >= threshold).astype(int),
                                zero_division=0)
            outer_f1 = f1_score(y_val, (oof_predictions[val_indices] >= threshold).astype(int),
                                zero_division=0)
            threshold_scores = {
                "threshold": threshold,
                "inner_f1_thr": inner_f1,
                "train_f1_thr": train_f1,
                "f1_thr": outer_f1,
            }
        rows.append({
            "fold": fold,
            "train": train_score,
            "validation": val_scores[selection_metric],
            "gap": train_score - val_scores[selection_metric],
            **val_scores,
            "inner_best": study.best_value,
            **threshold_scores,
            **study.best_params,
        })
    return pd.DataFrame(rows), oof_predictions


def tuning_report(
    study,
    nested_scores: pd.DataFrame,
    selection_metric: str,
    top: int = 5,
    partial_year: int = None,
    title: str = None,
    include_optimism: bool = True,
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
    # Com threshold afinado, o inner_best é o F1 no melhor threshold: compara com o F1 outer nesse threshold.
    outer_metric = "f1_thr" if "f1_thr" in nested_scores.columns else "validation"
    outer_summary = yearly_score_summary(
        nested_scores,
        outer_metric,
        partial_year,
    )
    optimism = inner - outer_summary["mean"]
    lines = [
        f"{title or 'Tuning on the whole development set'} ({len(study.trials)} Optuna "
        f"trials, metric: {selection_metric})",
        f"Best hyperparameters: {study.best_params}",
        f"Best mean CV score:   {study.best_value:.3f}  "
        "(score used to rank the trials and pick the winner -- the best of all trials, "
        "so optimistic; not the model's score)",
        "",
        f"Top {top} trials:",
        trials.sort_values(
            f"mean {selection_metric}",
            ascending=False,
        ).head(top).to_string(index=False, float_format=lambda value: f"{value:.3f}"),
    ]
    if not include_optimism:
        return "\n".join(lines)
    lines += [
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
