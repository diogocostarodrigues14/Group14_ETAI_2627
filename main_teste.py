import sys
import os
import yaml
import tempfile
import pandas as pd
from datetime import datetime

import optuna
from sklearn.model_selection import TimeSeriesSplit 

from src.preprocessing import (
    add_engineered_features, 
    apply_log_transform,
    drop_duplicate_rows, 
    drop_empty_rows, 
    split_features_target, 
    clean_dataset
)
from src.data import load_data # Adapta se o nome/path for diferente
from src.evaluate import build_scorers, cross_validate_pipeline, optimize_f1_threshold # Adapta
from src.model import build_pipeline # Adapta
from src.tuning import nested_cross_validate, tune_pipeline, tuning_report

def load_config() -> dict:
    config_path = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def main():
    config = load_config()
    run = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_type = config["model"]["type"]
    train_path = config["data"].get("train_path") or config["data"]["path"]
    test_path = config["data"].get("test_path")

    # =========================================================
    # 1. CARREGAR E ORDENAR TREINO (CRÍTICO PARA IMPUTAÇÃO)
    # =========================================================
    df = load_data(train_path)
    
    # ALTERAÇÃO 2: Forçar a ordenação pelo tempo

    df_clean, n_empty = drop_empty_rows(df, min_missing_share=0.9)
    df_clean = clean_dataset(df_clean, config["diagnostics"])  # inclui log_transform
    df_clean = drop_duplicate_rows(df_clean, id_column=config["data"].get("id_column"))
    
    print(df_clean.columns.tolist())

    if config["preprocessing"].get("add_engineered_features", False):
        df_clean = add_engineered_features(df_clean)

    mnar_sources = config["preprocessing"].get("mnar_indicator_sources", [])
    
    # Lembra-te: O ID do cliente (id_costumer) TEM de transitar para o X_dev!
    X, y = split_features_target(df_clean, config["data"], mnar_sources)
    X_dev, y_dev = X, y

    # =========================================================
    # 2. CARREGAR E ORDENAR TESTE
    # =========================================================
    if test_path:
        df_test = load_data(test_path)
        
        
        df_test_clean = clean_dataset(df_test, config["diagnostics"])
        if config["preprocessing"].get("add_engineered_features", False):
            df_test_clean = add_engineered_features(df_test_clean)
        X_test, _ = split_features_target(df_test_clean, config["data"], mnar_sources)

    # =========================================================
    # 3. CROSS-VALIDATION TEMPORAL
    # =========================================================
    cv_config = config["cv"]
    
    # ALTERAÇÃO 4: TimeSeriesSplit. Substitui o StratifiedKFold e o "shuffle".
    cv = TimeSeriesSplit(
        n_splits=cv_config.get("n_splits", 5),
        gap=cv_config.get("gap", 0) 
    )

    metrics = cv_config["metrics"]
    selection_metric = cv_config["selection_metric"]
    scorers = build_scorers(metrics)
    n_jobs = cv_config.get("n_jobs", 1)

    selection_config = config.get("feature_selection") or {}
    selection_enabled = selection_config.get("enabled", False)

    print(f"Model: {model_type} | selection metric: {selection_metric} | "
          f"{cv_config.get('n_splits', 5)}-fold TimeSeries CV | feature selection: "
          f"{'min_votes ' + str(selection_config.get('min_votes', 2)) if selection_enabled else 'off'}")
    
    if test_path:
        print(f"Data: {len(X_dev)} development rows | {len(X_test)} test rows locked away (not used)")

    cache_dir = tempfile.mkdtemp(prefix="pipeline_cache_") # deleted at the end of the run
    
    # Constrói o Pipeline (que agora lá dentro já usa a tua fábrica nova com o ImputadorTemporalAvancado)
    pipeline = build_pipeline(config["preprocessing"], config["model"], selection_config, memory=cache_dir)
    floor_pipeline = build_pipeline(config["preprocessing"], {"type": "dummy"})

    floor_scores, _ = cross_validate_pipeline(
        floor_pipeline, X_dev, y_dev, cv,
        {selection_metric: scorers[selection_metric]}, selection_metric, n_jobs
    )

    fold_scores, oof_proba = cross_validate_pipeline(
        pipeline, X_dev, y_dev, cv, scorers, selection_metric, n_jobs
    )

    print("\nNo-model floor")
    print(f"  {selection_metric}: {floor_scores['validation'].mean():.3f}")
    print(f"\nDefault hyperparameters")
    print(f"  {selection_metric}: {fold_scores['validation'].mean():.3f} ± "
          f"{fold_scores['validation'].std(ddof=1):.3f}")
    print(f"  train-validation gap: {fold_scores['gap'].mean():+.3f}")
    print("\nScores by fold")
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
        inner_cv = TimeSeriesSplit(
            n_splits=tuning_config["n_splits"],
            gap=cv_config.get("gap", 0),
        )
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        print(f"\nTuning ({n_trials} trials, nested TimeSeries CV) ...", flush=True)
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
        print(
            f"  {selection_metric}: {final_scores['validation'].mean():.3f} ± "
            f"{final_scores['validation'].std(ddof=1):.3f} "
            "(honest estimate of the tuned model)"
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
        print("\n" + tuning_report(study, final_scores, selection_metric))

    print(
        f"\nAll metrics ({'tuned model' if tuning_enabled else 'default hyperparameters'}, "
        "mean ± std)"
    )
    for name in metrics:
        print(
            f"  {name:<18s} {final_scores[name].mean():.3f} ± "
            f"{final_scores[name].std(ddof=1):.3f}"
        )

    print("\nScores by fold")
    print(final_scores.to_string(index=False, float_format=lambda value: f"{value:.3f}"))

    if test_path:
        decision_threshold, threshold_results = optimize_f1_threshold(y_dev, oof_proba)
        print(
            f"\nThreshold escolhido por F1 OOF: {decision_threshold:.2f} "
            f"(F1={threshold_results.iloc[0]['f1']:.3f}, "
            f"precisão={threshold_results.iloc[0]['precision']:.3f}, "
            f"recall={threshold_results.iloc[0]['recall']:.3f})"
        )
        print("Top thresholds OOF:")
        print(threshold_results.head(5).to_string(index=False, float_format=lambda value: f"{value:.3f}"))

    pipeline.fit(X_dev, y_dev)
    print(f"\nFinal model refit on all {len(X_dev)} development rows")

    if test_path:
        test_probabilities = pipeline.predict_proba(X_test)[:, 1]
        test_predictions = (test_probabilities >= decision_threshold).astype(int)
        id_column = config["diagnostics"].get("id_column", "ID")
        submission = pd.DataFrame({
            "ID": df_test_clean[id_column].to_numpy(),
            "repeat_purchase_90d": test_predictions,
        })
        results_dir = config.get("output", {}).get("results_dir", "results")
        os.makedirs(results_dir, exist_ok=True)
        submission_path = os.path.join(results_dir, "submission.csv")
        submission.to_csv(submission_path, index=False)
        print(
            f"Submission saved to '{submission_path}' "
            f"({len(submission)} rows)."
        )

    if selection_enabled:
        all_features = [
            f"numeric__{feature}"
            for feature in config["preprocessing"]["numeric_features"]
        ] + [
            f"categorical__{feature}"
            for feature in config["preprocessing"]["categorical_features"]
        ]
        selector = pipeline.named_steps["select"]
        kept_features = [
            feature
            for feature, selected in zip(all_features, selector.support_)
            if selected
        ]
        print(
            f"Features kept: {len(kept_features)} of {len(all_features)}"
        )
        for feature in kept_features:
            print(f"  {feature}")

if __name__ == "__main__":
    main()