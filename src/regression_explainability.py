"""Explicações SHAP do modelo de regressão (gasto nos 90 dias, em euros).

Mesma estrutura da classificação (src/explainability.py):
Global: SHAP bar e beeswarm sobre `n_rows` compras com recompra do treino.
Local: SHAP waterfall de compras do test que o classificador marca como 1;
por omissão a de gasto previsto mais baixo e a de mais alto (`ids` no config).
Ficheiros: shap_bar.png, shap_beeswarm.png, shap_waterfall_<ID>.png, shap_global.csv.
"""

from hashlib import sha256
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.explainability import readable_values
from src.regression import (
    feature_report, load_regression_config, prepare_prediction_data, prepare_training_data,
)


def explain_saved_regression_model(
    config_path: Path, model_path: Path, output_dir: Path,
    n_rows: int = 300, n_background: int = 80, random_state: int = 42, ids=None,
):
    """Grava os gráficos e o CSV global; confirma que o SHAP reconstrói a previsão."""
    import matplotlib.pyplot as plt
    import shap

    if n_rows < 2 or n_background < 1:
        raise ValueError("At least two purchases are required to explain the model.")
    config = load_regression_config(config_path)
    artifact = joblib.load(model_path)
    pipeline = artifact["pipeline"]
    estimator = pipeline["model"].estimator_
    report = feature_report(pipeline)
    names = report.loc[report.selected, "feature"].tolist()
    if names != artifact["selected_features"]:
        raise ValueError("The saved feature list differs from the fitted selector.")

    # Compras com recompra do treino, as mesmas em que o modelo foi treinado.
    raw = pd.read_csv(config["project_root"] / config["data"]["train_path"])
    X, y, _ = prepare_training_data(raw, config)
    date = config["yearly_cv"]["date_column"]
    cutoff = pd.Timestamp(artifact["label_maturity_cutoff"])
    eligible = X.loc[y.notna() & X[date].lt(cutoff)]
    if len(eligible) != artifact["regression_fit_rows"]:
        raise ValueError("The explanation data does not match the saved training population.")

    def model_input(rows):
        return np.asarray(pipeline[:-1].transform(rows.reset_index(drop=True)), dtype=float)

    # "Compra média": n_background compras do treino ao acaso, como na classificação.
    background = model_input(
        eligible.sample(n=min(n_background, len(eligible)), random_state=random_state))
    # Com 6 features o SHAP exato só precisa de 64 combinações por compra.
    if len(names) <= 8:
        explainer = shap.Explainer(estimator.predict, background, algorithm="exact", feature_names=names)
    else:
        explainer = shap.Explainer(estimator, background, feature_names=names)

    def explain(rows):
        matrix = model_input(rows)
        explanation = explainer(matrix)
        error = np.abs(explanation.base_values + explanation.values.sum(axis=1)
                       - estimator.predict(matrix))
        if not np.isfinite(error).all() or error.max() > 0.01:
            raise ValueError("SHAP contributions do not reconstruct the raw spend to one cent.")
        return explanation, float(error.max())

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Global: bar (quanto cada feature mexe, em média, no gasto) e beeswarm (em que sentido).
    sample = eligible.sample(n=min(n_rows, len(eligible)), random_state=random_state)
    explanation, max_error = explain(sample)
    for name, plot in [("shap_bar", shap.plots.bar), ("shap_beeswarm", shap.plots.beeswarm)]:
        plot(explanation, max_display=15, show=False)
        plt.savefig(output_dir / f"{name}.png", dpi=150, bbox_inches="tight")
        plt.close("all")
    importance = pd.DataFrame({
        "feature": names, "mean_absolute_shap_eur": np.abs(explanation.values).mean(axis=0),
    }).sort_values("mean_absolute_shap_eur", ascending=False)
    importance.to_csv(output_dir / "shap_global.csv", index=False)

    metadata = {
        "selected_model": artifact["selected_model"],
        "model_sha256": sha256(Path(model_path).read_bytes()).hexdigest(),
        "sample_size": len(sample), "background_size": len(background), "seed": random_state,
        "max_shap_error_eur": max_error, "local_purchase_id": None,
    }
    local = pd.DataFrame(columns=["feature", "value", "shap_value_eur"])

    # Local: compras do test que o classificador marca como 1 (só essas recebem gasto).
    classifier = config["project_root"] / config["classifier_path"]
    if not classifier.is_file():
        print("Classifier missing: SHAP waterfalls skipped (run python main.py).")
        print(f"SHAP saved to {output_dir}")
        return importance, local, metadata
    from src.regression_workflow import classifier_decisions

    test = pd.read_csv(config["project_root"] / config["data"]["test_path"])
    id_column = config["diagnostics"].get("id_column", "ID")
    decisions, _ = classifier_decisions(config, test)
    X_test, frame = prepare_prediction_data(test, config)
    X_test.index = frame[id_column].to_numpy()
    positive = decisions.loc[decisions[config["data"]["classification_target"]].eq(1), id_column]
    X_test = X_test.loc[X_test.index.isin(positive)]
    spend = pd.Series(pipeline.predict(X_test), index=X_test.index)
    labels = {spend.idxmin(): "gasto previsto mais baixo", spend.idxmax(): "gasto previsto mais alto"}
    chosen = list(ids) if ids else list(labels)
    missing = [row_id for row_id in chosen if row_id not in X_test.index]
    if missing:
        raise ValueError(f"IDs not in the test purchases classified as 1: {missing}")
    rows = X_test.loc[chosen]
    explanation, error = explain(rows)
    metadata["max_shap_error_eur"] = max(max_error, error)
    shown = readable_values(pipeline, rows, names)
    for i, row_id in enumerate(rows.index):
        purchase = explanation[i]
        purchase.display_data = shown.iloc[i].to_numpy(dtype=object)
        label = f" ({labels[row_id]})" if row_id in labels else ""
        shap.plots.waterfall(purchase, max_display=12, show=False)
        plt.title(f"Compra {row_id}{label}: gasto previsto {spend[row_id]:,.0f} €", fontsize=10)
        plt.savefig(output_dir / f"shap_waterfall_{row_id}.png", dpi=150, bbox_inches="tight")
        plt.close("all")

    first = rows.index[0]
    metadata["local_purchase_id"] = first
    local = pd.DataFrame({
        "feature": names, "value": shown.loc[first, names].to_numpy(),
        "shap_value_eur": explanation.values[0],
    }).sort_values("shap_value_eur", key=abs, ascending=False)
    print(f"SHAP saved to {output_dir} (global {len(sample)} purchases, waterfalls {chosen})")
    return importance, local, metadata
