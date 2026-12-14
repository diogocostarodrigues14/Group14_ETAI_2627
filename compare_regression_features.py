"""Compare fixed Ridge inputs using the current shared preprocessing and CV."""

from pathlib import Path

import optuna

from src.data import load_data
from src.regression import (
    DEFAULT_FEATURE_SET,
    load_regression_config,
    evaluate_models,
    prepare_training_data,
    select_model,
)


def main():
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    root = Path(__file__).resolve().parent
    config = load_regression_config(root / "config_regression.yaml")
    config["feature_selection"]["enabled"] = False
    feature_sets = ["shared_annual_imputation", DEFAULT_FEATURE_SET]
    raw = load_data(root / config["data"]["train_path"])
    X, y, _ = prepare_training_data(raw, config, feature_sets)
    scores = evaluate_models(config, X, y, model_names=["ridge"], feature_sets=feature_sets)
    summary = select_model(scores)
    output = root / config["regression"]["results_dir"] / "ridge_11_vs_29"
    output.mkdir(parents=True, exist_ok=True)
    scores.to_csv(output / "yearly.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
