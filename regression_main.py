"""Validate and fit the configured 90-day spend model, or reuse a saved fit."""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd

from src.regression import REGRESSORS, load_regression_config, prepare_training_data
from src.regression_evaluation import evaluate_models, select_model
from src.regression_workflow import (
    explain_if_enabled, fit_and_save, load_parameters, new_run, save_predictions, save_report,
)


def parse_args(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or (argv[0].startswith("-") and argv[0] not in ("-h", "--help")):
        argv.insert(0, "run")
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command, help_text in [
        ("run", "Validate, fit and predict with the configured model (default)."),
        ("train", "Fit a separate model without validation or predictions."),
        ("predict", "Predict with the fitted classifier and spend model."),
        ("evaluate", "Compare regressors without replacing the fitted model."),
    ]:
        sub = commands.add_parser(command, help=help_text)
        sub.add_argument("--config", type=Path, default=Path("config_regression.yaml"))
        if command in ("run", "predict"):
            sub.add_argument("--classification", type=Path, help="Check supplied decisions against the classifier.")
        if command == "predict":
            sub.add_argument("--model", type=Path)
            sub.add_argument("--input", type=Path)
            sub.add_argument("--output", type=Path)
        else:
            sub.add_argument("--model-name", choices=list(REGRESSORS))
            sub.add_argument("--trials", type=int)
            group = sub.add_mutually_exclusive_group()
            group.add_argument("--stage", choices=("default", "tuned"))
            group.add_argument("--no-tuning", action="store_const", const="default", dest="stage")
            if command != "evaluate":
                group.add_argument("--params", type=Path, help="Refit from a parameter JSON without searching.")
    args = parser.parse_args(argv)
    if getattr(args, "trials", None) is not None:
        if args.trials < 1 or args.stage == "default" or getattr(args, "params", None):
            parser.error("--trials requires a positive integer and tuning.")
    return args


def predict_saved(config, *, model=None, input_path=None, output=None, supplied=None, joint=False):
    root, settings = config["project_root"], config["regression"]
    path = model or root / settings["model_path"]
    source = input_path or root / config["data"]["test_path"]
    if not path.is_file() or not (root / config["classifier_path"]).is_file():
        raise FileNotFoundError("Run python main.py first to train both models.")
    if output and (output.suffix.lower() != ".csv" or output.resolve() == source.resolve()
                   or output.resolve().is_relative_to((root / settings["results_dir"]).resolve())):
        raise ValueError("Choose a separate CSV outside the release and input data.")
    artifact = joblib.load(path)
    name = artifact["selected_model"]
    run = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    results = root / settings["results_dir"]
    destination = output or results / f"submission_{name}_{run}.csv"
    combined = root / settings["combined_path"]
    if joint and input_path:
        combined = combined.with_name(f"combined_predictions_{run}.csv")
    return save_predictions(
        config, artifact["pipeline"], pd.read_csv(source), destination, supplied=supplied,
        combined_path=combined if joint else None,
        classification_path=combined.parent / f"submission_classification_{run}.csv" if joint else None,
    )


def main(argv=None):
    args = parse_args(argv)
    config = load_regression_config(args.config)
    root, settings = config["project_root"], config["regression"]
    if args.command == "predict":
        return predict_saved(config, model=args.model, input_path=args.input, output=args.output,
                             supplied=args.classification)

    saved = load_parameters(args.params) if getattr(args, "params", None) else None
    name = args.model_name or (saved["selected_model"] if saved else config["model"]["type"])
    tune = args.stage == "tuned" or args.trials is not None
    if args.stage is None and not saved:
        tune = tune or config["tuning"]["enabled"]
    stage = "saved" if saved else ("tuned" if tune else "configured")
    if tune:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
    raw = pd.read_csv(root / config["data"]["train_path"])
    X, y, _ = prepare_training_data(raw, config)
    run = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.command == "evaluate":
        folder = new_run(config, "evaluation")
        scores = evaluate_models(
            config, X, y, model_names=[name] if args.model_name else None,
            stages=("configured", "tuned") if tune else ("configured",), trials=args.trials,
        )
        scores.to_csv(folder / "yearly_results.csv", index=False)
        summary = select_model(scores)
        summary.to_csv(folder / "model_comparison.csv", index=False)
        print(summary.round(4).to_string(index=False))
        print(f"Results saved to '{folder}'")
        return

    # One-off experiments must leave the configured delivery model intact.
    separate = args.command == "train" or saved is not None or args.model_name is not None or tune
    folder = new_run(config, f"{name}_{stage}") if separate else root / settings["results_dir"]
    model_path = folder / "regression.joblib" if separate else root / settings["model_path"]
    if args.command == "run" and not saved:
        print(f"Model: {name} | metric: MAE | parameters: {stage}", flush=True)
        scores = evaluate_models(config, X, y, model_names=[name], stages=(stage,), trials=args.trials)
    pipeline = fit_and_save(config, X, y, folder, name, stage, args.trials,
                            saved=saved, model_path=model_path)
    explain_if_enabled(config, args.config, model_path,
                       folder / "shap" if separate else root / config["explain"]["output_dir"])
    if args.command == "train":
        return
    submission = None
    if (root / config["classifier_path"]).is_file():
        submission = folder / f"submission_{name}_{run}.csv"
        save_predictions(
            config, pipeline, pd.read_csv(root / config["data"]["test_path"]), submission,
            supplied=args.classification,
            combined_path=folder / "combined_predictions.csv" if separate else root / settings["combined_path"],
        )
    else:
        print("Classifier missing. Run python main.py to generate conditional predictions.")
    if not saved:
        metadata = json.loads((folder / "best_parameters.json").read_text(encoding="utf-8"))
        save_report(config, folder, run, scores, metadata, len(raw) - len(X), submission)


if __name__ == "__main__":
    main()
