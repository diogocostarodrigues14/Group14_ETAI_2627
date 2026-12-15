"""Explain the saved spend estimator on a reproducible sample of labelled purchases."""

from hashlib import sha256
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.regression import feature_report, load_regression_config, prepare_training_data


def explain_saved_regression_model(
    config_path: Path, model_path: Path, output_dir: Path,
    max_rows: int = 150, random_state: int = 42,
):
    """Write explanations and verify SHAP against the estimator before clipping."""
    import shap
    from matplotlib.figure import Figure

    if max_rows < 2:
        raise ValueError("At least two purchases are required to explain the model.")
    config = load_regression_config(config_path)
    artifact = joblib.load(model_path)
    pipeline = artifact["pipeline"]
    estimator = pipeline["model"].estimator_
    report = feature_report(pipeline)
    names = report.loc[report.selected, "feature"].tolist()
    if names != artifact["selected_features"]:
        raise ValueError("The saved feature list differs from the fitted selector.")

    raw = pd.read_csv(config["project_root"] / config["data"]["train_path"])
    X, y, frame = prepare_training_data(raw, config)
    date = config["yearly_cv"]["date_column"]
    cutoff = pd.Timestamp(artifact["label_maturity_cutoff"])
    eligible = X.loc[y.notna() & X[date].lt(cutoff)]
    if len(eligible) != artifact["regression_fit_rows"]:
        raise ValueError("The explanation data does not match the saved training population.")
    sample = eligible.sample(n=min(max_rows, len(eligible)), random_state=random_state)
    id_column = config["diagnostics"].get("id_column", "ID")
    ids = frame.loc[sample.index, id_column].to_numpy()
    sample = sample.reset_index(drop=True)
    matrix = np.asarray(pipeline[:-1].transform(sample), dtype=float)
    raw_pred = estimator.predict(matrix)
    delivered = pipeline.predict(sample)
    np.testing.assert_allclose(np.maximum(raw_pred, 0), delivered)

    background = matrix[:50]
    # Six selected inputs require just 64 coalitions. Evaluate the predictor
    # directly to preserve sklearn's exact behaviour around split thresholds.
    if len(names) <= 8:
        explainer = shap.Explainer(estimator.predict, background, algorithm="exact", feature_names=names)
    else:
        explainer = shap.Explainer(estimator, background, feature_names=names)
    explanation = explainer(matrix)
    values = np.asarray(explanation.values).reshape(matrix.shape)
    base = np.broadcast_to(np.asarray(explanation.base_values).ravel(), (len(ids),))
    error = np.abs(base + values.sum(axis=1) - raw_pred)
    if not np.isfinite(error).all() or error.max() > 0.01:
        raise ValueError("SHAP contributions do not reconstruct the raw spend to one cent.")

    output_dir.mkdir(parents=True, exist_ok=True)
    predictions = pd.DataFrame({
        id_column: ids, "raw_prediction_eur": raw_pred, "prediction_eur": delivered,
    })
    contributions = pd.DataFrame(values, columns=["shap_" + name for name in names])
    pd.concat([predictions.assign(base_value_eur=base), contributions], axis=1).to_csv(
        output_dir / "shap_values.csv", index=False,
    )
    importance = pd.DataFrame({
        "feature": names, "mean_absolute_shap_eur": np.abs(values).mean(axis=0),
    }).sort_values("mean_absolute_shap_eur", ascending=False)
    importance.to_csv(output_dir / "shap_global.csv", index=False)
    local = pd.DataFrame({
        "feature": names, "scaled_feature_value": matrix[0], "shap_value_eur": values[0],
        "base_value_eur": base[0], "raw_prediction_eur": raw_pred[0],
        "prediction_eur": delivered[0],
    }).sort_values("shap_value_eur", key=abs, ascending=False)
    local.to_csv(output_dir / "shap_local.csv", index=False)
    _plot_importance(importance, Figure(figsize=(9, 6)), output_dir / "shap_global.png")

    metadata = {
        "selected_model": artifact["selected_model"], "stage": artifact["stage"],
        "model_sha256": sha256(model_path.read_bytes()).hexdigest(),
        "feature_set": artifact["feature_set"], "selected_feature_count": len(names),
        "sample_size": len(ids), "background_size": len(background), "seed": random_state,
        "shap_explainer": type(explainer).__name__,
        "local_purchase_id": ids[0], "local_predicted_spend_eur": delivered[0],
        "local_raw_spend_eur": raw_pred[0], "local_shap_base_value_eur": base[0],
        "max_shap_error_eur": error.max(),
    }
    pd.Series(metadata, name="value").to_csv(output_dir / "explanation_metadata.csv")
    print(f"Verified SHAP for {len(ids)} purchases in {output_dir}")
    return importance, local, metadata


def _plot_importance(importance, figure, path):
    axes = figure.subplots()
    rows = importance.head(12).iloc[::-1]
    axes.barh(rows.feature, rows.mean_absolute_shap_eur, color="#14766a")
    axes.set_xlabel("Mean absolute SHAP contribution (€)")
    axes.set_title("90-day conditional spend • global importance")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
