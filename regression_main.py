"""Run the yearly spend workflow or any one of its stages."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import optuna
import pandas as pd

from src.data import load_data
from src.regression import (
    load_regression_config,
    build_regression_pipeline,
    model_choice,
    prepare_training_data,
    run_evaluation,
    run_prediction,
    run_training,
    save_model,
    set_model_output_paths,
    train_final_model,
    validate_pipeline,
)


def run_workflow(args):
    config = load_regression_config(args.config)
    root = config["project_root"]
    settings = config["regression"]
    name, features = model_choice(config, args.model_name, args.feature_set)
    set_model_output_paths(config, name, no_tuning=args.no_tuning)
    raw = load_data(root / config["data"]["train_path"])
    X, y, _ = prepare_training_data(raw, config, [features])
    print(f"{name} | {features} | {config['yearly_cv']['gap_days']}-day gap")
    print(f"{len(raw) - len(X)} empty rows removed | {len(X)} purchases | {y.count()} spend labels")

    with TemporaryDirectory(prefix="spend_yearly_") as cache:
        floor = build_regression_pipeline(config, "dummy", features, memory=cache)
        pipeline = build_regression_pipeline(config, name, features, memory=cache)
        scores = {
            "median": validate_pipeline(config, floor, X, y, "dummy"),
            "default": validate_pipeline(config, pipeline, X, y, name),
        }
        if config["tuning"]["enabled"]:
            trials = args.trials or config["tuning"]["n_trials"]
            print(f"Tuning with {trials} trials per outer year", flush=True)
            scores["tuned"] = validate_pipeline(config, pipeline, X, y, name, tuned=True, trials=trials)

    results = pd.concat(scores, names=["stage", "index"]).reset_index(level="stage")
    results_dir = root / settings["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(results_dir / "yearly.csv", index=False)
    print("Mean scores across validation years")
    print(results.groupby("stage", sort=False)[["MAE", "RMSE", "R2"]].mean().round(4))
    print("Scores by validation year")
    final_scores = scores["tuned"] if "tuned" in scores else scores["default"]
    print(final_scores.drop(columns="best_params").round(4).to_string(index=False))

    pipeline, metadata = train_final_model(config, X, y, name, features, args.trials)
    model_path = save_model(config, pipeline, metadata)

    decisions = args.classification or root / settings["classification_path"]
    if decisions.exists() or args.classification:
        output = args.output or root / settings["output_path"]
        run_prediction(args.config, root / config["data"]["test_path"], decisions, output, model_path)
    else:
        print(f"Skipped prediction. Provide classifier decisions in {decisions} or use --classification.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", default="run", choices=("run", "evaluate", "train", "predict"))
    parser.add_argument("--config", type=Path, default=Path("config_regression.yaml"))
    parser.add_argument("--no-tuning", action="store_true", help="Save a separate default-parameter fit for run or train.")
    parser.add_argument("--trials", type=int, help="Override the number of Optuna trials.")
    parser.add_argument("--model-name", choices=("ridge", "decision_tree", "random_forest", "gradient_boosting"))
    parser.add_argument("--feature-set", help="Spend candidate set from config_regression.yaml.")
    parser.add_argument("--input", type=Path, help="Raw purchase CSV for predict.")
    parser.add_argument("--classification", type=Path, help="Classifier decisions for every input ID.")
    parser.add_argument("--output", type=Path, help="Output CSV for conditional spend predictions.")
    parser.add_argument("--model", type=Path, help="Saved model to load for predict.")
    args = parser.parse_args()
    if args.no_tuning and (args.command not in ("run", "train") or args.trials is not None):
        parser.error("--no-tuning is available with run or train and cannot be combined with --trials.")
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    if args.command == "run":
        run_workflow(args)
    elif args.command == "evaluate":
        run_evaluation(
            args.config, args.trials,
            model_names=[args.model_name] if args.model_name else None,
            feature_sets=[args.feature_set] if args.feature_set else None,
        )
    elif args.command == "train":
        run_training(args.config, args.model_name, args.feature_set, args.trials, no_tuning=args.no_tuning)
    else:
        if args.input is None or args.classification is None:
            parser.error("predict requires --input and --classification.")
        run_prediction(args.config, args.input, args.classification, args.output, args.model)


if __name__ == "__main__":
    main()
