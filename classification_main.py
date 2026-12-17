import os
import shutil
import sys
import tempfile
from datetime import datetime

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
import yaml

from src.data import load_data
from src.evaluate_yearly import (
    build_scorers,
    cross_validate_pipeline,
    yearly_score_summary,
)
from src.model import build_pipeline
from src.preprocessing import prepare_purchases
from src.temporal_split import YearlyExpandingWindowSplit
from src.tuning_yearly import nested_cross_validate, tune_pipeline, tuning_report
from src.explainability import explain_model
from src.results import save_run, save_scores
from predict import predict


def load_config() -> dict:
    config_path = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    with open(config_path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def fit_save_predict(pipeline, X_dev, y_dev, df_test, config, model_type, run,
                     decision_threshold, selection_enabled, replace_delivered=True):
    """Treina o modelo final com todos os dados, grava-o (com o threshold) e gera a submissão.

    replace_delivered=False (runs de tuning): grava só models/pipeline_<modelo>_<run>.joblib
    e não substitui o modelo entregue (output.model_path), tal como na regressão.
    """
    test_path = df_test is not None
    kept_features, transformed_features = [], []
    pipeline.fit(X_dev, y_dev)
    print(f"\nFinal model refit on all {len(X_dev)} development rows")
    pipeline.set_params(memory=None)

    output_config = config.get("output", {})
    models_dir = output_config.get("models_dir", "models")
    os.makedirs(models_dir, exist_ok=True)
    model_path = os.path.join(
        models_dir,
        f"pipeline_{model_type}_{run}.joblib",
    )
    artifact = {
        "pipeline": pipeline,
        "threshold": decision_threshold,
        "model_type": model_type,
        "run": run,
    }
    joblib.dump(artifact, model_path)
    delivered_path = output_config.get(
        "model_path",
        os.path.join(models_dir, "model.joblib"),
    )
    if replace_delivered:
        os.makedirs(os.path.dirname(delivered_path) or ".", exist_ok=True)
        joblib.dump(artifact, delivered_path)
        latest_model_path = delivered_path
    else:
        latest_model_path = f"{delivered_path} not replaced (tuning run)"
    print(
        f"Model artifact saved to '{model_path}' "
        f"(delivered model: '{latest_model_path}')"
    )

    submission_path = None
    if test_path:
        predictions = predict(
            df_test,
            pipeline,
            config,
            threshold=decision_threshold,
        )
        results_dir = output_config.get("results_dir", "results")
        os.makedirs(results_dir, exist_ok=True)
        id_column = config["diagnostics"].get(
            "id_column",
            config["data"].get("id_column", "ID"),
        )
        target_column = config["data"]["target"]
        submission = predictions[[id_column, "prediction"]].rename(
            columns={"prediction": target_column}
        )
        submission_path = os.path.join(
            results_dir,
            f"submission_{model_type}_{run}.csv",
        )
        submission.to_csv(submission_path, index=False)
        print(
            f"Submission saved to '{submission_path}' "
            f"({len(submission)} rows)."
        )

    if selection_enabled:
        transformed_features = (
            pipeline.named_steps["prep"]
            .named_steps["transformacoes"]
            .get_feature_names_out()
        )
        selector = pipeline.named_steps["select"]
        if len(transformed_features) != len(selector.support_):
            raise ValueError(
                "Feature-name count does not match the selector input width: "
                f"{len(transformed_features)} names for {len(selector.support_)} "
                "selected-feature flags."
            )
        kept_features = [
            feature
            for feature, selected in zip(transformed_features, selector.support_)
            if selected
        ]
        print(
            f"Features kept: {len(kept_features)} of "
            f"{len(transformed_features)}"
        )
        for feature in kept_features:
            print(f"  {feature}")

    return model_path, latest_model_path, submission_path, kept_features, transformed_features


def main():
    config = load_config()
    run = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_type = config["model"]["type"]
    train_path = config["data"].get("train_path") or config["data"]["path"]
    test_path = config["data"].get("test_path")
    date_column = config.get("yearly_cv", {}).get("date_column", "purchase_date")
    gap_days = config.get("yearly_cv", {}).get("gap_days", 90)
    initial_train_years = config.get("yearly_cv", {}).get("initial_train_years", 2)

    X_dev, y_dev, _, n_empty = prepare_purchases(load_data(train_path), config, training=True)

    if test_path:
        df_test = load_data(test_path)

    cv_config = config["cv"]
    cv = YearlyExpandingWindowSplit(
        date_column=date_column,
        initial_train_years=initial_train_years,
        gap_days=gap_days,
    )
    outer_years = cv.validation_years(X_dev)
    latest_date = pd.to_datetime(X_dev[date_column], errors="coerce").max()
    partial_year = (
        int(latest_date.year)
        if latest_date.month < 12
        else None
    )
    partial_year_count = (
        int(pd.to_datetime(X_dev[date_column]).dt.year.eq(partial_year).sum())
        if partial_year is not None
        else 0
    )
    metrics = cv_config["metrics"]
    selection_metric = cv_config["selection_metric"]
    scorers = build_scorers(metrics)
    n_jobs = cv_config.get("n_jobs", 1)

    selection_config = config.get("feature_selection") or {}
    selection_enabled = selection_config.get("enabled", False)
    print(
        f"Model: {model_type} | metric: {selection_metric} | "
        f"yearly expanding CV: {len(outer_years)} folds "
        f"({outer_years[0]}-{outer_years[-1]}) | "
        f"initial training: {initial_train_years} calendar years | "
        f"gap: {gap_days} days | feature selection: "
        f"{'on' if selection_enabled else 'off'}"
    )
    print(f"Rows removed as mostly empty: {n_empty}")
    if test_path:
        print(
            f"Data: {len(X_dev)} development rows | "
            f"{len(df_test)} test rows locked away (not used)"
        )

    cache_dir = tempfile.mkdtemp(prefix="yearly_pipeline_cache_")
    pipeline = build_pipeline(
        config["preprocessing"],
        config["model"],
        selection_config,
        memory=cache_dir,
    )
    tuning_config = config.get("tuning", {})
    tuning_enabled = tuning_config.get("enabled", False)
    if not tuning_enabled:
        # Sem tuning: só reconstrói o modelo final com os parâmetros e o threshold do config.
        # Não faz CV: os parâmetros foram escolhidos com todos os anos, por isso uma CV aqui
        # seria otimista. A nota honesta é a do nested da run de tuning indicada no config.
        decision_threshold = float(tuning_config["threshold"])
        model_path, latest_model_path, submission_path, kept_features, transformed_features = fit_save_predict(
            pipeline, X_dev, y_dev, df_test if test_path else None, config, model_type, run,
            decision_threshold, selection_enabled,
        )
        honest_note = (
            f"No cross-validation in this run: the parameters and threshold come from the tuning run "
            f"{tuning_config.get('final_run', 'n/a')}, which chose them with all years, so a CV here "
            f"would be optimistic.\nHonest score of these settings (nested CV in that run, "
            f"complete years): F1 {tuning_config.get('honest_f1', 'n/a')}"
        )
        print("\n" + honest_note)
        sections = [
            f"Model artifact: {model_path}",
            f"Delivered model: {latest_model_path}",
            f"Rows removed as mostly empty: {n_empty}",
            honest_note,
            f"Threshold from config: {decision_threshold:.3f}",
        ]
        if submission_path:
            sections.append(f"Submission file: {submission_path}")
        if test_path and config.get("explain", {}).get("enabled", False):
            explanations = explain_model(
                pipeline, X_dev, df_test, decision_threshold, config, model_type, run
            )
            print(explanations)
            sections.append(explanations)
        if selection_enabled:
            sections.append(
                f"Features kept: {len(kept_features)} of {len(transformed_features)}\n"
                + "\n".join(kept_features)
            )
        report_config = dict(config)
        report_config["yearly_cv"] = {
            "date_column": date_column,
            "initial_train_years": initial_train_years,
            "gap_days": gap_days,
        }
        report_path = save_run(
            config.get("output", {}).get("results_dir", "results"), run, report_config, "\n\n".join(sections)
        )
        print(f"Full report saved to '{report_path}'")
        shutil.rmtree(cache_dir, ignore_errors=True)
        return

    floor_pipeline = build_pipeline(
        config["preprocessing"],
        {"type": "dummy"},
    )

    floor_scores, _ = cross_validate_pipeline(
        floor_pipeline,
        X_dev,
        y_dev,
        cv,
        {selection_metric: scorers[selection_metric]},
        selection_metric,
        n_jobs,
    )
    floor_scores.insert(1, "validation_year", outer_years)
    fold_scores, oof_proba = cross_validate_pipeline(
        pipeline,
        X_dev,
        y_dev,
        cv,
        scorers,
        selection_metric,
        n_jobs,
    )
    fold_scores.insert(1, "validation_year", outer_years)

    print("\nNo-model floor")
    floor_summary = yearly_score_summary(
        floor_scores,
        "validation",
        partial_year,
    )
    complete_years = [
        year for year in outer_years if year != partial_year
    ]
    print(
        f"  {selection_metric}: {floor_summary['mean']:.3f} "
        f"(complete years: {complete_years})"
    )
    if floor_summary["partial_score"] is not None:
        print(
            f"  {partial_year} partial year: "
            f"{floor_summary['partial_score']:.3f} "
            f"(n={partial_year_count})"
        )
    print("\nDefault hyperparameters")
    default_summary = yearly_score_summary(
        fold_scores,
        "validation",
        partial_year,
    )
    print(
        f"  {selection_metric}: {default_summary['mean']:.3f} ± "
        f"{default_summary['std']:.3f} "
        f"(complete years: {complete_years})"
    )
    if default_summary["partial_score"] is not None:
        print(
            f"  {partial_year} partial year: "
            f"{default_summary['partial_score']:.3f} "
            f"(n={partial_year_count})"
        )
    default_gap_summary = yearly_score_summary(
        fold_scores,
        "gap",
        partial_year,
    )
    print(
        f"  train-validation gap: {default_gap_summary['mean']:+.3f}"
    )
    print("\nScores by validation year")
    print(fold_scores.to_string(index=False, float_format=lambda value: f"{value:.3f}"))

    final_scores = fold_scores
    tuning_config = config.get("tuning", {})
    tuning_enabled = tuning_config.get("enabled", False)

    if tuning_enabled:
        search_spaces = tuning_config.get("search_spaces") or {}
        if model_type not in search_spaces:
            raise ValueError(
                f"Tuning is enabled but config.yaml has no tuning.search_spaces for "
                f"'{model_type}'. Add one or set tuning.enabled: false."
            )

        search_space = dict(search_spaces[model_type])
        if selection_enabled:
            search_space.update(selection_config.get("search_space") or {})

        n_trials = tuning_config["n_trials"]
        tuning_seed = tuning_config["random_state"]
        inner_initial_years = config.get("yearly_cv", {}).get(
            "inner_initial_train_years",
            1,
        )
        inner_cv = YearlyExpandingWindowSplit(
            date_column=date_column,
            initial_train_years=inner_initial_years,
            gap_days=gap_days,
        )
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        print(
            f"\nTuning ({n_trials} trials, yearly nested CV; "
            f"inner initial training: {inner_initial_years} calendar year(s), "
            f"gap: {gap_days} days) ...",
            flush=True,
        )
        final_scores, oof_proba = nested_cross_validate(
            pipeline,
            X_dev,
            y_dev,
            cv,
            inner_cv,
            scorers,
            selection_metric,
            search_space,
            n_trials,
            tuning_seed,
            n_jobs=n_jobs,
            tune_threshold=True,
        )
        final_scores.insert(1, "validation_year", outer_years)
        tuned_summary = yearly_score_summary(
            final_scores,
            "f1_thr",
            partial_year,
        )
        print(
            f"  F1 at the inner threshold: {tuned_summary['mean']:.3f} ± "
            f"{tuned_summary['std']:.3f} "
            f"(honest estimate, complete years: {complete_years})"
        )
        if tuned_summary["partial_score"] is not None:
            print(
                f"  {partial_year} partial year: "
                f"{tuned_summary['partial_score']:.3f} "
                f"(n={partial_year_count})"
            )

        pipeline, study = tune_pipeline(
            pipeline,
            X_dev,
            y_dev,
            inner_cv,
            scorers[selection_metric],
            search_space,
            n_trials,
            tuning_seed,
            n_jobs=n_jobs,
            tune_threshold=True,
        )
        # Threshold final: vem do melhor trial do tuning final (inner folds de todos os anos),
        # escolhido junto com os hiperparâmetros.
        final_threshold, final_inner_f1 = study.best_trial.user_attrs["threshold"], study.best_value
        print("  Chosen hyperparameters:")
        for name, value in study.best_params.items():
            name = name.replace("model__", "")
            print(
                f"    {name:<20s} {value:.4g}"
                if isinstance(value, float)
                else f"    {name:<20s} {value}"
            )
        print(
            "\n"
            + tuning_report(
                study,
                final_scores,
                selection_metric,
                partial_year=partial_year,
            )
        )

    threshold_section = None
    if tuning_enabled:
        # Cada split escolheu o seu threshold nos inner folds; o ano outer só avalia (F1 honesto).
        honest_thr = yearly_score_summary(final_scores, "f1_thr", partial_year)
        thr_gap = yearly_score_summary(
            final_scores.assign(gap_thr=final_scores["train_f1_thr"] - final_scores["f1_thr"]),
            "gap_thr",
            partial_year,
        )
        thr_optimism = yearly_score_summary(final_scores, "inner_f1_thr", partial_year)["mean"] - honest_thr["mean"]
        threshold_lines = [
            "Threshold chosen on the inner folds only (the outer year only evaluates; "
            "per-year values in 'Yearly scores at the threshold used')",
            f"  honest F1 with the inner threshold, complete years = "
            f"{honest_thr['mean']:.3f} ± {honest_thr['std']:.3f}",
        ]
        if honest_thr["partial_score"] is not None:
            threshold_lines.append(
                f"  partial year {partial_year}                               = {honest_thr['partial_score']:.3f}"
            )
        threshold_lines += [
            f"  train-validation gap at the threshold              = {thr_gap['mean']:+.3f}",
            f"  optimism (inner F1 - outer F1)                     = {thr_optimism:+.3f}",
            f"  final threshold (inner folds of the final tuning, all years) = "
            f"{final_threshold:.3f} (score used to rank the trials: {final_inner_f1:.3f}; "
            "not the model's score)",
        ]
        threshold_section = "\n".join(threshold_lines)
        print("\n" + threshold_section)
        chosen = final_threshold
        threshold_source = "chosen on the inner folds of the final tuning"
    else:
        # Sem tuning: usa o threshold escolhido na última corrida com tuning (CV aninhada).
        chosen = tuning_config["threshold"]
        threshold_source = "from config (chosen by the last tuning run)"
    decision_threshold = float(chosen)
    print(f"\nThreshold {threshold_source}: {decision_threshold:.3f}")

    if tuning_enabled:
        # O que o melhor trial do inner escolheu em cada split: threshold + hiperparâmetros,
        # e como se portou no ano de validação com esse threshold.
        param_columns = [c for c in final_scores.columns if "__" in c]
        yearly_title = "Best on the inner folds, per validation year (threshold + hyperparameters used)"
        yearly_table = final_scores[
            ["validation_year", "threshold", "f1_thr", *param_columns]
        ].rename(columns={
            "f1_thr": "validation F1",
            **{c: c.split("__")[-1] for c in param_columns},
        })
    else:
        yearly_title = "Scores by validation year (threshold 0.5)"
        yearly_table = final_scores
    yearly_table = yearly_table.to_string(index=False, float_format=lambda value: f"{value:.4g}")
    print(f"\n{yearly_title}")
    print(yearly_table)

    # Cada ano avaliado com o threshold que usou: com tuning, o escolhido no inner desse split;
    # sem tuning, o do config. Gaps: treino - validação e tuning (inner) - validação.
    year_values = pd.to_datetime(X_dev[date_column], errors="coerce").dt.year
    used = (final_scores["threshold"] if tuning_enabled
            else pd.Series(decision_threshold, index=final_scores.index))
    yearly_rows = []
    for i, year in enumerate(final_scores["validation_year"]):
        mask = (year_values == year).to_numpy() & np.isfinite(oof_proba)
        y_year = y_dev.to_numpy()[mask].astype(int)
        pred = (oof_proba[mask] >= used.iloc[i]).astype(int)
        row = {"validation_year": year, "n": int(mask.sum()), "threshold": used.iloc[i]}
        if tuning_enabled:
            tuning_f1 = final_scores["inner_f1_thr"].iloc[i]
            row["train F1"] = final_scores["train_f1_thr"].iloc[i]
        row["validation F1"] = f1_score(y_year, pred, zero_division=0)
        if tuning_enabled:
            row["gap train-val"] = row["train F1"] - row["validation F1"]
            row["gap tuning-val"] = tuning_f1 - row["validation F1"]
        row["precision"] = precision_score(y_year, pred, zero_division=0)
        row["recall"] = recall_score(y_year, pred, zero_division=0)
        row["accuracy"] = accuracy_score(y_year, pred)
        row["roc_auc"] = roc_auc_score(y_year, oof_proba[mask])
        row["average_precision"] = average_precision_score(y_year, oof_proba[mask])
        yearly_rows.append(row)
    yearly_df = pd.DataFrame(yearly_rows)
    yearly_at_threshold = yearly_df.to_string(index=False, float_format=lambda value: f"{value:.3f}")
    print("\nYearly scores at the threshold used")
    print(yearly_at_threshold)

    # Resumo honesto: média ± desvio dos anos completos, cada ano com o seu threshold
    # (roc_auc e average_precision não dependem do threshold). Ano parcial à parte.
    complete = yearly_df[yearly_df["validation_year"] != partial_year]
    partial = yearly_df[yearly_df["validation_year"] == partial_year]
    summary_metrics = ["validation F1", "precision", "recall", "accuracy", "roc_auc", "average_precision"]
    metrics_lines = [
        ("Honest metrics, mean ± std over complete years " if tuning_enabled
         else "Metrics at the config threshold, mean ± std over complete years ")
        + f"{complete_years}" + (" (each year at its inner threshold)" if tuning_enabled else f" (threshold {decision_threshold})")
    ]
    for name in summary_metrics:
        line = f"  {name.replace('validation ', ''):<18s} {complete[name].mean():.3f} ± {complete[name].std(ddof=1):.3f}"
        if not partial.empty:
            line += f"   (partial {partial_year}: {partial[name].iloc[0]:.3f}, n={int(partial['n'].iloc[0])})"
        metrics_lines.append(line)
    metrics_summary = "\n".join(metrics_lines)
    print("\n" + metrics_summary)

    # Run de tuning: não substitui o modelo entregue (models/model.joblib).
    model_path, latest_model_path, submission_path, kept_features, transformed_features = fit_save_predict(
        pipeline, X_dev, y_dev, df_test if test_path else None, config, model_type, run,
        decision_threshold, selection_enabled, replace_delivered=False,
    )
    output_config = config.get("output", {})
    headline_metric = "f1_thr" if tuning_enabled else selection_metric
    headline_label = (f"{selection_metric} at the inner threshold (honest)" if tuning_enabled
                      else f"{selection_metric} (threshold 0.5)")
    final_summary = yearly_score_summary(
        final_scores,
        headline_metric,
        partial_year,
    )
    report_sections = [
        f"Model artifact: {model_path}",
        f"Delivered model: {latest_model_path}",
        f"Rows removed as mostly empty: {n_empty}",
        (
            f"Complete-year {headline_label}: "
            f"{final_summary['mean']:.3f} ± {final_summary['std']:.3f} "
            f"(years: {complete_years})"
        ),
        (
            f"Partial year {partial_year} {headline_label}: "
            f"{final_summary['partial_score']:.3f} "
            f"(n={partial_year_count})"
            if final_summary["partial_score"] is not None
            else "No partial validation year."
        ),
        metrics_summary,
        f"{yearly_title}:",
        yearly_table,
        "Yearly scores at the threshold used:",
        yearly_at_threshold,
        threshold_section or "Threshold not tuned in this run (tuning.enabled: false).",
        f"Threshold {threshold_source}: {decision_threshold:.3f}",
    ]
    if submission_path:
        report_sections.append(f"Submission file: {submission_path}")
    if test_path and config.get("explain", {}).get("enabled", False):
        explanations = explain_model(
            pipeline, X_dev, df_test, decision_threshold, config, model_type, run
        )
        print(explanations)
        report_sections.append(explanations)
    if tuning_enabled:
        report_sections.append(
            tuning_report(
                study,
                final_scores,
                selection_metric,
                partial_year=partial_year,
                title=("Final tuning on all years (chooses the final hyperparameters and threshold; "
                       "no outer year, so its score is optimistic)"),
                include_optimism=False,
            )
        )
    if selection_enabled:
        report_sections.append(
            f"Features kept: {len(kept_features)} of {len(transformed_features)}\n"
            + "\n".join(kept_features)
        )

    report_config = dict(config)
    if tuning_enabled:
        # Cabeçalho com os parâmetros do modelo final (os do tuning), não os do config.
        final_params = {k.split("__", 1)[1]: v for k, v in study.best_params.items() if k.startswith("model__")}
        report_config["model"] = {**config["model"],
                                  "params": {**(config["model"].get("params") or {}), **final_params}}
        if "select__min_votes" in study.best_params:
            report_config["feature_selection"] = {**selection_config,
                                                  "min_votes": study.best_params["select__min_votes"]}
    report_config["yearly_cv"] = {
        "date_column": date_column,
        "initial_train_years": initial_train_years,
        "inner_initial_train_years": config.get("yearly_cv", {}).get(
            "inner_initial_train_years",
            1,
        ),
        "gap_days": gap_days,
        "validation_years": outer_years,
    }
    results_dir = output_config.get("results_dir", "results")
    report_path = save_run(
        results_dir,
        run,
        report_config,
        "\n\n".join(report_sections),
    )

    final_validation_summary = yearly_score_summary(
        final_scores,
        "validation",
        partial_year,
    )
    untuned_summary = yearly_score_summary(
        fold_scores,
        "validation",
        partial_year,
    )
    floor_summary = yearly_score_summary(
        floor_scores,
        "validation",
        partial_year,
    )
    row = {
        "run": run,
        "data": train_path,
        "model": model_type,
        "tuned": tuning_enabled,
        "metric": selection_metric,
        "mean": final_validation_summary["mean"],
        "std": final_validation_summary["std"],
        "mean_all_validation_years": final_scores["validation"].mean(),
        "partial_year": partial_year,
        "partial_year_score": final_validation_summary["partial_score"],
        "threshold": decision_threshold,
        "honest_f1_threshold": honest_thr["mean"] if tuning_enabled else None,
        "untuned": untuned_summary["mean"],
        "floor": floor_summary["mean"],
    }
    for year, score in zip(
        final_scores["validation_year"],
        final_scores["validation"],
    ):
        row[f"year_{year}"] = score

    scoreboard_path = output_config.get("scoreboard", "results/runs.csv")
    runs = save_scores(scoreboard_path, row)
    print(
        "\nRun scoreboard (best mean score first):\n"
        + runs.head(10).to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}",
        )
    )
    print(f"Full report saved to '{report_path}'")
    shutil.rmtree(cache_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
