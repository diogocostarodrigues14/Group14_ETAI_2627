"""Explicações SHAP do modelo de classificação (repeat_purchase_90d).

Global: SHAP bar (quanto cada feature mexe, em média, na probabilidade) e
beeswarm (em que sentido e para quem), sobre compras do treino.
Local: SHAP waterfall de compras do test; por omissão a compra com a
probabilidade mais baixa e a com a mais alta.

Corre no fim do main (main_teste2.py) com o modelo acabado de treinar, ou
sozinho sobre o modelo guardado:
    python -m src.explainability
Resultados em results/explainability/classificacao/.
"""
import os

import matplotlib

matplotlib.use("Agg")  # guarda as imagens sem abrir janelas
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.preprocessing import clean_dataset, split_features_target


def model_input(pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """As linhas como o modelo as recebe: pré-processamento + seleção, com nomes legíveis."""
    prep = pipeline.named_steps["prep"]
    Xt = np.asarray(prep.transform(X))
    names = np.array(
        [n.split("__", 1)[-1] for n in prep.named_steps["transformacoes"].get_feature_names_out()],
        dtype=object,
    )
    if "select" in pipeline.named_steps:
        selector = pipeline.named_steps["select"]
        return pd.DataFrame(selector.transform(Xt), columns=names[selector.get_support()], index=X.index)
    return pd.DataFrame(Xt, columns=names, index=X.index)


def readable_values(pipeline, X: pd.DataFrame, columns) -> pd.DataFrame:
    """Valores para mostrar ao lado do SHAP: depois da imputação e do feature
    engineering, antes do log e da escala. Colunas one-hot aparecem como sim/não."""
    data = X
    for name, step in pipeline.named_steps["prep"].steps:
        if name == "log_transform":
            break
        data = step.transform(data)
    data = pd.DataFrame(data, index=X.index)
    encoded = model_input(pipeline, X)
    out = pd.DataFrame(index=X.index)
    for col in columns:
        if col in data.columns:
            values = data[col]
            out[col] = values.round(2) if pd.api.types.is_numeric_dtype(values) else values
        else:  # coluna one-hot, ex.: salesperson_X
            out[col] = np.where(encoded[col] == 1, "sim", "não")
    return out


def shap_explanation(pipeline, X, X_background, n_background: int = 80, random_state=None):
    """SHAP da probabilidade de voltar a comprar para as linhas de X.
    Base value = probabilidade média sobre `n_background` compras do treino;
    base + contribuições = probabilidade do modelo."""
    model = pipeline.named_steps["model"]
    background = model_input(
        pipeline, X_background.sample(min(n_background, len(X_background)), random_state=random_state)
    )
    Z = model_input(pipeline, X)
    explainer = shap.PermutationExplainer(lambda v: model.predict_proba(np.asarray(v))[:, 1], background,
                                          seed=random_state)
    return explainer(Z, max_evals=2 * Z.shape[1] + 1)


def explain_global(pipeline, X, config: dict, out_dir: str) -> str:
    """SHAP bar + beeswarm sobre compras do treino; devolve o ranking em texto."""
    cfg = config.get("explain", {})
    seed = cfg.get("random_state", 42)
    os.makedirs(out_dir, exist_ok=True)

    sample = X.sample(min(cfg.get("n_rows", 300), len(X)), random_state=seed)
    explanation = shap_explanation(pipeline, sample, X, cfg.get("n_background", 80), seed)
    for name, plot in [("shap_bar", shap.plots.bar), ("shap_beeswarm", shap.plots.beeswarm)]:
        plot(explanation, max_display=15, show=False)
        plt.savefig(os.path.join(out_dir, f"{name}.png"), dpi=150, bbox_inches="tight")
        plt.close("all")

    ranking = (pd.Series(np.abs(explanation.values).mean(axis=0), index=explanation.feature_names,
                         name="mean_abs_shap")
               .sort_values(ascending=False))
    ranking.to_csv(os.path.join(out_dir, "shap_global.csv"))
    return ("\nSHAP global: média |SHAP| = variação média da probabilidade de voltar a comprar, "
            f"em {len(sample)} compras do treino\n"
            + ranking.to_string(float_format=lambda v: f"{v:.4f}")
            + f"\nGráficos: {out_dir} (shap_bar.png, shap_beeswarm.png)\n")


def explain_rows(pipeline, X_background, rows: pd.DataFrame, threshold: float, config: dict,
                 out_dir: str, labels=None) -> str:
    """SHAP waterfall de cada linha de `rows` (o índice dá o nome ao ficheiro), com os
    valores reais das features, e um relatório em texto com as 5 maiores contribuições."""
    if rows.empty:
        return ""
    cfg = config.get("explain", {})
    seed = cfg.get("random_state", 42)
    os.makedirs(out_dir, exist_ok=True)

    explanation = shap_explanation(pipeline, rows, X_background, cfg.get("n_background", 80), seed)
    shown = readable_values(pipeline, rows, explanation.feature_names)
    probabilities = pipeline.predict_proba(rows)[:, 1]
    labels = labels or {}

    report = "\nSHAP local (probabilidade de voltar a comprar em 90 dias)\n"
    contributions_all = []
    for i, row_id in enumerate(rows.index):
        person = explanation[i]
        person.display_data = shown.iloc[i].to_numpy(dtype=object)
        prediction = int(probabilities[i] >= threshold)
        label = f" ({labels[row_id]})" if row_id in labels else ""
        shap.plots.waterfall(person, max_display=12, show=False)
        plt.title(f"Compra {row_id}{label}: probabilidade {probabilities[i]:.2f} "
                  f"-> previsão {prediction} (threshold {threshold})", fontsize=10)
        plt.savefig(os.path.join(out_dir, f"shap_waterfall_{row_id}.png"), dpi=150, bbox_inches="tight")
        plt.close("all")

        contributions = pd.Series(person.values, index=person.feature_names)
        contributions_all.append(pd.DataFrame({
            "ID": row_id, "feature": contributions.index, "valor": shown.iloc[i].values,
            "shap": contributions.values,
        }))
        top = contributions.reindex(contributions.abs().sort_values(ascending=False).index)[:5]
        report += (f"\nCompra {row_id}{label}: probabilidade {probabilities[i]:.3f} -> previsão {prediction}\n"
                   f"  base {float(person.base_values):.3f} + contribuições = probabilidade\n"
                   + "".join(f"    {name:<40s} = {str(shown.iloc[i][name]):<10s} {value:+.3f}\n"
                             for name, value in top.items()))
    pd.concat(contributions_all).to_csv(os.path.join(out_dir, "shap_local.csv"), index=False)
    return report + f"\nGráficos: {out_dir} (shap_waterfall_<ID>.png)\n"


def explain_model(pipeline, X_dev, df_test, threshold: float, config: dict,
                  model_type: str, run: str) -> str:
    """Tudo junto: SHAP global + as compras do test que se querem explicar
    (explain.ids no config; vazio = a de probabilidade mais baixa e a mais alta).
    Guarda os ficheiros numa pasta por modelo e run
    (results/explainability/classificacao/<modelo>_<run>/) e devolve o relatório em texto."""
    out_dir = os.path.join(config.get("output", {}).get("results_dir", "results"),
                           "explainability", "classificacao", f"{model_type}_{run}")
    report = explain_global(pipeline, X_dev, config, out_dir)

    id_col = config["diagnostics"].get("id_column", "ID")
    test = clean_dataset(df_test, config["diagnostics"])
    X_test, _ = split_features_target(test, config["data"],
                                      config["preprocessing"].get("mnar_indicator_sources", []))
    X_test.index = test[id_col].to_numpy()
    probabilities = pd.Series(pipeline.predict_proba(X_test)[:, 1], index=X_test.index)
    labels = {probabilities.idxmin(): "prevê pouco", probabilities.idxmax(): "prevê muito"}
    ids = config.get("explain", {}).get("ids") or list(labels)
    report += explain_rows(pipeline, X_dev, X_test.loc[ids], threshold, config, out_dir, labels)

    with open(os.path.join(out_dir, "explicacoes.txt"), "w", encoding="utf-8") as f:
        f.write(report)
    return report


def main() -> None:
    import joblib
    import yaml

    from src.data import load_data
    from src.preprocessing import drop_empty_rows

    with open("config.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    artifact = joblib.load(config.get("output", {}).get("model_path", "models/model.joblib"))
    mnar = config["preprocessing"].get("mnar_indicator_sources", [])
    df, _ = drop_empty_rows(load_data(config["data"]["train_path"]), min_missing_share=0.9)
    X_dev, _ = split_features_target(clean_dataset(df, config["diagnostics"]), config["data"], mnar)

    print(f"Modelo: run {artifact.get('run')} | threshold {artifact['threshold']}")
    print(explain_model(artifact["pipeline"], X_dev, load_data(config["data"]["test_path"]),
                        artifact["threshold"], config, artifact["model_type"], artifact["run"]))


if __name__ == "__main__":
    main()
