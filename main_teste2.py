import os
import shutil
import sys
import tempfile
from datetime import datetime

import joblib
import optuna
import pandas as pd
import yaml

from src.data import load_data
from src.evaluate_yearly import (
    build_scorers,
    cross_validate_pipeline,
    oof_classification_report,
    select_threshold_by_oof_f1,
    threshold_scores_by_year,
    yearly_score_summary,
)
from src.model import build_pipeline
from src.preprocessing import (
    clean_dataset,
    drop_duplicate_rows,
    drop_empty_rows,
    split_features_target,
)
from src.temporal_split import YearlyExpandingWindowSplit
from src.tuning_yearly import nested_cross_validate, tune_pipeline, tuning_report
from src.explainability import explain_model
from src.results import save_run, save_scores
from predict import predict


def load_config() -> dict:
    config_path = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    with open(config_path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def main():
    config = load_config()
    run = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_type = config["model"]["type"]
    train_path = config["data"].get("train_path") or config["data"]["path"]
    test_path = config["data"].get("test_path")
    date_column = config.get("yearly_cv", {}).get("date_column", "purchase_date")
    gap_days = config.get("yearly_cv", {}).get("gap_days", 90)
    initial_train_years = config.get("yearly_cv", {}).get("initial_train_years", 2)

    df = load_data(train_path)
    df_clean, n_empty = drop_empty_rows(df, min_missing_share=0.9)
    df_clean = clean_dataset(df_clean, config["diagnostics"])
    mnar_sources = config["preprocessing"].get("mnar_indicator_sources", [])
    X_dev, y_dev = split_features_target(df_clean, config["data"], mnar_sources)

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
        )
        final_scores.insert(1, "validation_year", outer_years)
        tuned_summary = yearly_score_summary(
            final_scores,
            "validation",
            partial_year,
        )
        print(
            f"  {selection_metric}: {tuned_summary['mean']:.3f} ± "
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
        )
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

    threshold_scores = threshold_scores_by_year(
        y_dev,
        oof_proba,
        X_dev[date_column],
    )
    partial_year = threshold_scores.attrs["partial_year"]
    print(
        "\nTemporal OOF F1 by threshold "
        "(pooled OOF F1 selects the threshold; annual scores are diagnostic)"
    )
    if partial_year is not None:
        print(
            f"  Partial year: {partial_year} "
            "(reported separately from the complete-year mean)"
        )
    print(
        threshold_scores.to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}",
        )
    )
    best_threshold = select_threshold_by_oof_f1(threshold_scores)
    threshold_source = "selected by pooled OOF F1"
    if not tuning_enabled:
        # Sem tuning: usa o threshold escolhido na última corrida com tuning (CV aninhada).
        rows = threshold_scores["threshold"].sub(tuning_config["threshold"]).abs()
        best_threshold = threshold_scores.loc[rows.idxmin()]
        threshold_source = "from config (chosen by the last tuning run)"
    decision_threshold = float(best_threshold["threshold"])
    print(
        f"\nThreshold {threshold_source}: {decision_threshold:.3f} "
        f"(pooled F1={best_threshold['oof_f1']:.3f}; "
        f"mean complete-year F1={best_threshold['mean_complete_year_f1']:.3f})"
    )
    if partial_year is not None:
        print(
            f"  F1 for partial year {partial_year}: "
            f"{best_threshold['f1_partial_year']:.3f}"
        )

    print(
        f"\nAll metrics ({'tuned model' if tuning_enabled else 'default hyperparameters'}, "
        "mean ± std across complete years)"
    )
    for name in metrics:
        metric_summary = yearly_score_summary(
            final_scores,
            name,
            partial_year,
        )
        print(
            f"  {name:<18s} {metric_summary['mean']:.3f} ± "
            f"{metric_summary['std']:.3f}"
        )
        if metric_summary["partial_score"] is not None:
            print(
                f"    {partial_year} partial year: "
                f"{metric_summary['partial_score']:.3f}"
            )
    print("\nScores by validation year")
    print(final_scores.to_string(index=False, float_format=lambda value: f"{value:.3f}"))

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
    latest_model_path = output_config.get(
        "model_path",
        os.path.join(models_dir, "model.joblib"),
    )
    os.makedirs(os.path.dirname(latest_model_path) or ".", exist_ok=True)
    joblib.dump(artifact, latest_model_path)
    print(
        f"Model artifact saved to '{model_path}' "
        f"(latest model: '{latest_model_path}')"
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

    final_summary = yearly_score_summary(
        final_scores,
        selection_metric,
        partial_year,
    )
    report_sections = [
        f"Model artifact: {model_path}",
        f"Latest-model path: {latest_model_path}",
        f"Rows removed as mostly empty: {n_empty}",
        (
            f"Complete-year {selection_metric}: "
            f"{final_summary['mean']:.3f} ± {final_summary['std']:.3f} "
            f"(years: {complete_years})"
        ),
        (
            f"Partial year {partial_year} {selection_metric}: "
            f"{final_summary['partial_score']:.3f} "
            f"(n={partial_year_count})"
            if final_summary["partial_score"] is not None
            else "No partial validation year."
        ),
        "Yearly validation scores:",
        final_scores.to_string(index=False, float_format=lambda value: f"{value:.3f}"),
        f"Threshold {threshold_source}: {decision_threshold:.3f}",
        f"Mean complete-year F1 at selected threshold: "
        f"{best_threshold['mean_complete_year_f1']:.3f}",
        (
            f"Partial year {partial_year} F1 at selected threshold: "
            f"{best_threshold['f1_partial_year']:.3f}"
            if partial_year is not None
            else "No partial calendar year detected."
        ),
        "The threshold and the following OOF classification report use the same "
        "temporal OOF predictions; treat them as model-selection results, not an "
        "independent final performance estimate.",
        "Threshold comparison by validation year:",
        threshold_scores.to_string(index=False, float_format=lambda value: f"{value:.3f}"),
        oof_classification_report(
            y_dev,
            oof_proba,
            threshold=decision_threshold,
        ),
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
            )
        )
    if selection_enabled:
        report_sections.append(
            f"Features kept: {len(kept_features)} of {len(transformed_features)}\n"
            + "\n".join(kept_features)
        )

    report_config = dict(config)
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
