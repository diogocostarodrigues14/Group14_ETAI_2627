"""Global SHAP and local SHAP/LIME explanations for the fitted spend model."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.regression import load_regression_config, prepare_training_data


def explain_saved_regression_model(
    config_path: Path,
    model_path: Path | None = None,
    output_dir: Path | None = None,
    max_rows: int = 150,
    random_state: int = 42,
):
    config = load_regression_config(config_path)
    root = config["project_root"]
    model_path = model_path or (root / config["regression"]["model_path"])
    artifact = joblib.load(model_path)
    pipeline = artifact["pipeline"]
    fitted_estimator = pipeline.named_steps["model"].estimator_
    output_dir = output_dir or (root / config["regression"]["results_dir"] / "explanations" / artifact["selected_model"])
    output_dir.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(root / config["data"]["train_path"])
    X, y, cleaned_frame = prepare_training_data(raw, config, [artifact["feature_set"]])
    eligible = y.notna()
    if artifact.get("label_maturity_cutoff"):
        eligible &= X[config["yearly_cv"]["date_column"]] < pd.Timestamp(artifact["label_maturity_cutoff"])
    X_eligible = X.loc[eligible].reset_index(drop=True)
    eligible_ids = cleaned_frame.loc[eligible.to_numpy(), "ID"].reset_index(drop=True)

    if len(X_eligible) > max_rows:
        sample_positions = X_eligible.sample(n=max_rows, random_state=random_state).index.to_numpy()
        sample = X_eligible.iloc[sample_positions].reset_index(drop=True)
    else:
        sample_positions = np.arange(len(X_eligible))
        sample = X_eligible.copy()
    transformed = np.asarray(pipeline[:-1].transform(sample), dtype=float)
    feature_names = np.asarray(artifact["selected_features"], dtype=str)

    import shap

    background = transformed[: min(50, len(transformed))]
    try:
        explainer = shap.Explainer(fitted_estimator, background, feature_names=feature_names)
        shap_values = explainer(transformed)
    except Exception:
        # Generic model-agnostic fallback for estimators without a native SHAP adapter.
        explainer = shap.Explainer(
            fitted_estimator.predict,
            background,
            feature_names=feature_names,
        )
        shap_values = explainer(transformed, max_evals=2 * transformed.shape[1] + 1)

    values = np.asarray(shap_values.values)
    if values.ndim == 3:
        values = values[:, :, 0]
    mean_absolute = np.abs(values).mean(axis=0)
    global_summary = pd.DataFrame({
        "feature": feature_names,
        "mean_absolute_shap_eur": mean_absolute,
    }).sort_values("mean_absolute_shap_eur", ascending=False)
    global_summary.to_csv(output_dir / "shap_global.csv", index=False)

    local_position = 0
    local_values = values[local_position]
    local_prediction = float(pipeline.predict(sample.iloc[[local_position]])[0])
    base_value = np.asarray(shap_values.base_values)
    if base_value.ndim == 0:
        local_base = float(base_value)
    elif base_value.ndim == 1:
        local_base = float(base_value[local_position])
    else:
        local_base = float(base_value[local_position, 0])
    local_summary = pd.DataFrame({
        "feature": feature_names,
        "scaled_feature_value": transformed[local_position],
        "shap_value_eur": local_values,
    })
    local_summary["absolute_shap_value_eur"] = local_summary["shap_value_eur"].abs()
    local_summary = local_summary.sort_values("absolute_shap_value_eur", ascending=False)
    local_summary["base_value_eur"] = local_base
    local_summary["model_prediction_eur"] = local_prediction
    local_summary.to_csv(output_dir / "shap_local.csv", index=False)

    try:
        from matplotlib.figure import Figure
        figure = Figure(figsize=(9, 6))
        axes = figure.subplots()
        plot_data = global_summary.head(12).sort_values("mean_absolute_shap_eur")
        axes.barh(plot_data["feature"], plot_data["mean_absolute_shap_eur"])
        axes.set_xlabel("Mean absolute SHAP value (€)")
        axes.set_ylabel("Transformed model feature")
        axes.set_title("Regression — global SHAP importance")
        figure.tight_layout()
        figure.savefig(output_dir / "shap_global.png", dpi=160)
    except Exception as exc:
        print(f"SHAP plot was not created: {exc}")

    lime_status = "not_installed"
    try:
        from lime.lime_tabular import LimeTabularExplainer
        lime_explainer = LimeTabularExplainer(
            training_data=transformed,
            feature_names=feature_names.tolist(),
            mode="regression",
            discretize_continuous=True,
            random_state=random_state,
        )
        local_explanation = lime_explainer.explain_instance(
            transformed[local_position],
            fitted_estimator.predict,
            num_features=min(12, transformed.shape[1]),
        )
        lime_rows = pd.DataFrame(
            local_explanation.as_list(), columns=["feature_condition", "lime_weight_eur"]
        )
        lime_rows.to_csv(output_dir / "lime_local.csv", index=False)
        local_explanation.save_to_file(str(output_dir / "lime_local.html"))
        lime_status = "created"
    except ImportError:
        print("LIME is not installed. Install requirements.txt and rerun this command.")
    except Exception as exc:
        lime_status = f"error: {exc}"
        print(f"LIME explanation could not be created: {exc}")

    metadata = {
        "selected_model": artifact.get("selected_model"),
        "feature_set": artifact.get("feature_set"),
        "selected_feature_count": len(feature_names),
        "explained_returning_purchases": int(len(sample)),
        "local_purchase_id": int(eligible_ids.iloc[int(sample_positions[local_position])]),
        "local_predicted_spend_eur": local_prediction,
        "local_shap_base_value_eur": local_base,
        "lime_status": lime_status,
    }
    pd.Series(metadata, name="value").to_csv(output_dir / "explanation_metadata.csv", header=True)
    print(f"Regression explanations saved to {output_dir}")
    print(metadata)
    return global_summary, local_summary, metadata


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config_regression.yaml"))
    parser.add_argument("--model", type=Path, help="Override the saved regression model path.")
    parser.add_argument("--output-dir", type=Path, help="Override the explanation output directory.")
    parser.add_argument("--max-rows", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    explain_saved_regression_model(
        config_path=args.config,
        model_path=args.model,
        output_dir=args.output_dir,
        max_rows=args.max_rows,
        random_state=args.seed,
    )


if __name__ == "__main__":
    main()
