"""Regression reports, saved parameters and ID-aligned conditional predictions."""

import json
from hashlib import sha256
from pathlib import Path
from tempfile import mkdtemp

import joblib
import numpy as np
import pandas as pd
import yaml

from predict import predict
from src.regression import (
    REGRESSORS, SPEND_TARGET, feature_report, predict_batch,
    save_model, train_final_model,
)
from src.regression_explainability import explain_saved_regression_model


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def new_run(config, label):
    parent = config["project_root"] / config["regression"]["runs_dir"]
    parent.mkdir(exist_ok=True, parents=True)
    return Path(mkdtemp(prefix=label + "_", dir=parent))


def classifier_decisions(config, raw, supplied=None):
    """Use the classifier's saved threshold. Check any supplied CSV against this fit."""
    root = config["project_root"]
    shared = yaml.safe_load((root / config["shared_config"]).read_text(encoding="utf-8"))
    model = root / config["classifier_path"]
    classifier = joblib.load(model)
    threshold = float(classifier["threshold"])
    scores = predict(raw, classifier["pipeline"], shared, threshold=threshold)
    key = config["diagnostics"].get("id_column", "ID")
    target = config["data"]["classification_target"]
    decisions = scores[[key, "prediction"]].rename(columns={"prediction": target})
    if supplied is not None:
        previous = pd.read_csv(supplied).set_index(key)[target]
        if not previous.index.is_unique:
            raise ValueError("Classification CSV must contain unique purchase IDs.")
        current = decisions.set_index(key)[target]
        if len(previous) != len(current) or not previous.reindex(current.index).eq(current).all():
            raise ValueError("Classification CSV disagrees with the current classifier. Regenerate it.")
    return decisions, {
        "classifier_run": classifier.get("run"), "threshold": threshold,
        "classifier_sha256": digest(model), "input_rows": len(raw),
        "positive_rows": int(decisions[target].sum()),
    }


def load_parameters(path):
    """Read the parameter file produced by a final fit, never an outer-fold score."""
    saved = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(saved, dict) or saved.get("selected_model") not in REGRESSORS:
        raise ValueError(f"{path} must identify a supported regression model.")
    return saved


def fit_and_save(config, X, y, folder, name, stage, trials=None, *, saved=None, model_path=None):
    pipeline, metadata = train_final_model(
        config, X, y, name, stage=stage, n_trials=trials, saved=saved,
    )
    folder.mkdir(parents=True, exist_ok=True)
    path = model_path or folder / "regression.joblib"
    artifact = save_model(path, pipeline, metadata)
    reloaded = artifact["pipeline"]
    np.testing.assert_allclose(pipeline.predict(X.tail(10)), reloaded.predict(X.tail(10)))
    feature_report(reloaded).to_csv(folder / "feature_selection.csv", index=False)
    parameters = folder / "best_parameters.json"
    write_json(parameters, {**metadata, "model_sha256": digest(path)})
    print(f"Final model refit on {metadata['regression_fit_rows']} labelled purchases")
    print(f"Model artifact saved to '{path}'")
    print(f"Parameters saved to '{parameters}'")
    print(f'Use without tuning: python regression_main.py train --params "{parameters}"')
    return reloaded


def prediction_frames(config, pipeline, raw, decisions):
    """Match by ID because classification can reorder purchases during cleaning."""
    key = config["diagnostics"].get("id_column", "ID")
    target = config["data"]["classification_target"]
    spend = predict_batch(config, pipeline, raw, decisions)[[key, SPEND_TARGET]]
    combined = raw[[key]].merge(decisions[[key, target]], on=key, how="left", validate="1:1")
    combined[SPEND_TARGET] = combined[key].map(spend.set_index(key)[SPEND_TARGET])
    if not combined[target].eq(1).equals(combined[SPEND_TARGET].notna()):
        raise ValueError("Every positive classification must have exactly one spend estimate.")
    return spend, combined


def save_predictions(config, pipeline, raw, output, *, supplied=None, combined_path=None,
                     classification_path=None):
    decisions, details = classifier_decisions(config, raw, supplied)
    spend, combined = prediction_frames(config, pipeline, raw, decisions)
    classification = combined[decisions.columns]
    for path, frame in ((output, spend), (combined_path, combined), (classification_path, classification)):
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            frame.to_csv(path, index=False)
            print(f"Saved {len(frame)} rows to '{path}'")
    return details


def explain_if_enabled(config, config_path, model_path, output_dir):
    settings = config["explain"]
    if settings["enabled"]:
        explain_saved_regression_model(
            config_path, model_path, output_dir,
            settings["n_rows"], settings["n_background"], settings["random_state"],
            settings.get("ids") or None,
        )


def save_report(config, folder, run, scores, metadata, removed, submission=None):
    """Keep the classification report format, ranking regression runs by ascending MAE."""
    features = metadata["selected_features"]
    calendar = config["yearly_cv"]
    tuned = metadata["n_trials"] > 0
    source = {"configured": "config_regression.yaml", "saved": "saved JSON",
              "tuned": "new Optuna search"}[metadata["stage"]]
    report = [
        f"Run: {run}",
        f"Model: {metadata['selected_model']} | metric: MAE | parameters: {source}",
        f"Rows removed as mostly empty: {removed}",
        f"Training purchases: {metadata['training_purchase_rows']} | "
        f"labelled returners: {metadata['regression_fit_rows']}",
        f"Label maturity cutoff (exclusive): {metadata['label_maturity_cutoff']}",
        f"Tuning: {'on' if tuned else 'off'} | trials per search: {metadata['n_trials']}",
        f"SHAP: {'on' if config['explain']['enabled'] else 'off'}",
        f"Final parameters: {metadata['best_params']}",
        f"Feature selection votes: {metadata['min_votes']}",
    ]
    if scores is None:
        final_run = config["tuning"].get("final_run", "n/a")
        report += [
            "No cross-validation in this run: the parameters in config_regression.yaml were chosen "
            "using these years, so a CV here would be optimistic.",
            f"Honest score of these settings (nested yearly CV in the tuning run {final_run}, complete years "
            f"2019-2024): MAE {config['tuning'].get('honest_mae', 'n/a')}",
            f"Full report of that run: reports/regression/run_{final_run}.txt",
        ]
    else:
        rows = scores.loc[scores.model.eq(metadata["selected_model"])]
        floor = scores.loc[scores.model.eq("median"), "MAE"].mean()
        years = rows.validation_year.tolist()
        table = rows[["validation_year", "train_mae", "MAE", "RMSE", "R2", "n_validation_returners"]]
        report += [
            f"Yearly expanding CV: {years[0]}-{years[-1]} | initial training: "
            f"{calendar['initial_train_years']} calendar years | gap: {calendar['gap_days']} days",
            f"Median baseline MAE: {floor:.2f}",
            "Nested yearly validation" if tuned else
            "Fixed settings evaluated retrospectively. Selection may have used these years.",
            f"Complete-year means | MAE: {rows.MAE.mean():.2f} | RMSE: {rows.RMSE.mean():.2f} | "
            f"R2: {rows.R2.mean():.4f}",
            "Scores by validation year",
            table.to_string(index=False, float_format=lambda x: f"{x:.4f}"),
        ]
    report += [
        f"Features kept: {len(features)} of {len(config['preprocessing']['numeric_features'])}",
        *[f"  {feature}" for feature in features],
    ]
    if submission is not None:
        report.append(f"Predictions file: {submission}")
    path = folder / f"run_{run}.txt"
    report_text = "\n".join(report)
    path.write_text(report_text + "\n", encoding="utf-8")
    print(report_text)
    print(f"Full report saved to '{path}'")
    if scores is None:
        return
    scores.to_csv(folder / "yearly_results.csv", index=False)
    record = {
        "run": run, "data": config["data"]["train_path"], "model": metadata["selected_model"],
        "tuned": tuned, "metric": "MAE", "mean": rows.MAE.mean(), "std": rows.MAE.std(),
        "RMSE": rows.RMSE.mean(), "R2": rows.R2.mean(), "floor": floor,
        **{f"year_{year}": mae for year, mae in zip(years, rows.MAE)},
    }
    scoreboard = folder / "runs.csv"
    runs = pd.DataFrame([record])
    if scoreboard.exists():
        runs = pd.concat([pd.read_csv(scoreboard, dtype={"run": str}), runs], ignore_index=True)
    runs.sort_values("mean", kind="stable").to_csv(scoreboard, index=False)
