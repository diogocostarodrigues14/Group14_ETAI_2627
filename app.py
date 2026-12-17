"""Local app to use and explain the models: 90-day repurchase (classification)
and spend in those 90 days for purchases predicted as repurchase (regression).

Run (from the project root), after `python main.py` has trained both models:
    uv run streamlit run app.py

Opens at http://localhost:8501
"""

import os
from pathlib import Path

import altair as alt
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st
import yaml
from sklearn.base import clone
from sklearn.metrics import f1_score, precision_score, recall_score

from predict import predict
from src.data import load_data
from src.evaluate_yearly import build_scorers, cross_validate_pipeline
from src.explainability import readable_values
from src.preprocessing import prepare_purchases
from src.regression import (
    SPEND_TARGET, load_regression_config, predict_batch, prepare_prediction_data,
    prepare_training_data,
)
from src.temporal_split import YearlyExpandingWindowSplit

CONFIG_REGRESSAO = Path("config_regression.yaml")

st.set_page_config(page_title="90-day repurchase", page_icon="🛒", layout="wide")

# ---------------------------------------------------------------- estilo
# Cores (paleta de referência validada para daltonismo: azul, laranja, verde-água).
AZUL, LARANJA, AQUA = "#257de0", "#f47230", "#00b894"
CINZA, TEXTO2 = "#9c9c9c", "#666666"
RAMPA_AZUL = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
CORES_RESULTADO = alt.Scale(
    domain=["Returned", "Did not return", "Unknown (test)"],
    range=[AZUL, LARANJA, CINZA],
)
MESES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem; max-width: 1300px;}
      [data-testid="stMetric"] {
          background: #f5f7fa; border: 1px solid #e6e9ef; border-radius: 10px;
          padding: 12px 16px;
      }
      [data-testid="stMetricLabel"] p {color: #666666; font-size: 0.85rem;}
      h1 {font-weight: 700; letter-spacing: -0.5px;}
      .subtitulo {color: #666666; margin-top: -0.8rem; margin-bottom: 1.2rem;}
      .stTabs [data-baseweb="tab-list"] {gap: 6px;}
      .stTabs [data-baseweb="tab"] {padding: 8px 14px; border-radius: 8px 8px 0 0;}
    </style>
    """,
    unsafe_allow_html=True,
)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def grafico(chart, **kw):
    """Aplica o estilo comum aos gráficos Altair e mostra-os."""
    chart = chart.configure_axis(
        labelColor=TEXTO2, titleColor=TEXTO2, gridColor="#eeeeee", domainColor="#cccccc",
        labelFontSize=11, titleFontSize=12, titleFontWeight="normal",
    ).configure_view(strokeWidth=0).configure_legend(
        labelColor=TEXTO2, titleColor=TEXTO2, orient="top", title=None, labelFontSize=12, labelLimit=500,
    )
    st.altair_chart(chart, width="stretch", **kw)


# ---------------------------------------------------------------- dados e modelo
def caminho_modelo():
    with open("config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f).get("output", {}).get("model_path", "models/model.joblib")


@st.cache_resource
def carregar_modelo(data_ficheiro):
    """`data_ficheiro` = data de modificação do modelo: se for re-treinado, a app volta a carregá-lo."""
    with open("config.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    artefacto = joblib.load(caminho_modelo())
    return config, artefacto["pipeline"], float(artefacto.get("threshold", 0.5)), artefacto.get("run", "?")


@st.cache_data
def carregar_treino():
    config, _, _, _ = carregar_modelo(os.path.getmtime(caminho_modelo()))
    # A mesma preparação do classification_main.py (linhas vazias, limpeza, X/y).
    X, y, _, _ = prepare_purchases(load_data(config["data"]["train_path"]), config, training=True)
    return X, y


def features_do_modelo(pipeline, X):
    """Passa X pelo pré-processamento e pelo seletor: devolve o que o modelo recebe."""
    prep = pipeline.named_steps["prep"]
    Xt = np.asarray(prep.transform(X))
    nomes = np.array(
        [n.split("__", 1)[1] for n in prep.named_steps["transformacoes"].get_feature_names_out()],
        dtype=object,
    )
    if "select" in pipeline.named_steps:
        sel = pipeline.named_steps["select"]
        return pd.DataFrame(sel.transform(Xt), columns=nomes[sel.get_support()], index=X.index)
    return pd.DataFrame(Xt, columns=nomes, index=X.index)


def para_X(dados):
    """Linhas cruas (formato do test.csv) -> X no formato do pipeline (igual ao predict.py)."""
    X, _, _, _ = prepare_purchases(dados, config, training=False)
    return X


# ---------------------------------------------------------------- regressão (gasto)
def caminho_regressao():
    settings = load_regression_config(CONFIG_REGRESSAO)["regression"]
    return Path(settings["model_path"])


@st.cache_resource
def carregar_regressao(data_ficheiro):
    """Config e modelo de regressão; `data_ficheiro` recarrega-o se for re-treinado."""
    return load_regression_config(CONFIG_REGRESSAO), joblib.load(caminho_regressao())


def prever_gasto(dados, res):
    """Gasto previsto nos 90 dias, só para as compras que a classificação marca como 1."""
    decisoes = res[["ID", "prediction"]].rename(
        columns={"prediction": config_reg["data"]["classification_target"]})
    gasto = predict_batch(config_reg, pipeline_reg, dados, decisoes)
    return gasto[["ID", SPEND_TARGET]].rename(columns={SPEND_TARGET: "spend"})


@st.cache_resource(show_spinner="Preparing the regression SHAP...")
def explicador_gasto(data_ficheiro):
    """SHAP exato do gasto (6 features), com 80 compras com recompra do treino como 'compra média'."""
    raw = pd.read_csv(config_reg["project_root"] / config_reg["data"]["train_path"])
    X, y, _ = prepare_training_data(raw, config_reg)
    data = config_reg["yearly_cv"]["date_column"]
    elegiveis = X.loc[y.notna() & X[data].lt(pd.Timestamp(artefacto_reg["label_maturity_cutoff"]))]
    fundo = elegiveis.sample(min(80, len(elegiveis)), random_state=42).reset_index(drop=True)
    fundo = np.asarray(pipeline_reg[:-1].transform(fundo), dtype=float)
    return shap.Explainer(pipeline_reg["model"].estimator_.predict, fundo, algorithm="exact",
                          feature_names=artefacto_reg["selected_features"])


def explicar_gasto(dados, id_compra, n_feat):
    """Waterfall SHAP em euros: porque é que esta compra tem este gasto previsto."""
    with st.spinner("Computing SHAP..."):
        explicador = explicador_gasto(os.path.getmtime(caminho_regressao()))
        X_linha, _ = prepare_prediction_data(dados[dados.ID == id_compra], config_reg)
        sv = explicador(np.asarray(pipeline_reg[:-1].transform(X_linha), dtype=float))[0]
        sv.display_data = readable_values(
            pipeline_reg, X_linha, artefacto_reg["selected_features"]).iloc[0].to_numpy(dtype=object)
    base, final = float(sv.base_values), float(sv.base_values + sv.values.sum())
    st.markdown(
        f"The model starts at the **average spend (€{base:,.0f})** of returning purchases. Each feature "
        f"adds (red) or removes (blue) euros until it reaches the **predicted spend for this purchase "
        f"(€{max(final, 0):,.0f})**."
    )
    plt.figure()
    shap.plots.waterfall(sv, max_display=n_feat, show=False)
    st.pyplot(plt.gcf()); plt.close()
    st.caption(
        "Left of each bar is the feature's actual value (after imputation). The predicted spend is the total of "
        "the customer's purchases in the following 90 days; the current purchase is not included."
    )


@st.cache_data(show_spinner="Computing SHAP...")
def shap_global_gasto(dados, ids):
    """SHAP global do gasto (em €) para até 300 compras do ficheiro previstas como 1."""
    explicador = explicador_gasto(os.path.getmtime(caminho_regressao()))
    linhas = dados[dados.ID.isin(ids)]
    linhas = linhas.sample(min(300, len(linhas)), random_state=42)
    X_linhas, _ = prepare_prediction_data(linhas, config_reg)
    sv = explicador(np.asarray(pipeline_reg[:-1].transform(X_linhas), dtype=float))
    sv.display_data = readable_values(
        pipeline_reg, X_linhas, artefacto_reg["selected_features"]).to_numpy(dtype=float)
    return sv


@st.cache_data(show_spinner="Computing SHAP...")
def shap_global(dados):
    """SHAP de até 300 compras do ficheiro, explicadas contra 80 compras do treino."""
    X_treino, _ = carregar_treino()
    fundo = features_do_modelo(pipeline, X_treino.sample(80, random_state=42))
    x = features_do_modelo(pipeline, para_X(dados))
    x = x.sample(min(300, len(x)), random_state=42)
    modelo = pipeline.named_steps["model"]
    explainer = shap.PermutationExplainer(lambda v: modelo.predict_proba(np.asarray(v))[:, 1], fundo)
    return explainer(x, max_evals=2 * x.shape[1] + 1)


@st.cache_data(show_spinner="Computing out-of-fold predictions (yearly CV)... ~1 min", persist="disk")
def previsoes_oof(run_id):
    """Previsões da CV temporal com os parâmetros do modelo guardado (sem tuning).

    Cada compra do treino é prevista por um modelo que só viu anos anteriores.
    Os primeiros anos (só treino) ficam sem previsão (NaN). `run_id` serve só
    para o cache: se o modelo mudar, recalcula.
    """
    X, y = carregar_treino()
    cv_cfg = config.get("yearly_cv", {})
    cv = YearlyExpandingWindowSplit(
        date_column=cv_cfg.get("date_column", "purchase_date"),
        initial_train_years=cv_cfg.get("initial_train_years", 4),
        gap_days=cv_cfg.get("gap_days", 90),
    )
    _, oof = cross_validate_pipeline(clone(pipeline), X, y, cv, build_scorers(["f1"]), "f1")
    return pd.DataFrame({
        "customer_id": X["customer_id"].values,
        "purchase_date": pd.to_datetime(X["purchase_date"]).values,
        "y": np.asarray(y),
        "probability": np.asarray(oof, dtype=float),
    })


def oof_pronto(chave):
    """Botão para calcular as previsões out-of-fold (uma vez por sessão; fica em cache no disco)."""
    if st.session_state.get("oof_ok"):
        return previsoes_oof(run)
    if st.button("Compute training predictions (≈1 min, first time only)", key=chave):
        st.session_state["oof_ok"] = True
        return previsoes_oof(run)
    return None


def explicar_compra(dados, id_compra, n_feat, thr):
    """Gráfico em cascata (waterfall) SHAP de uma compra, com os valores reais das features."""
    with st.spinner("Computing SHAP..."):
        X_treino, _ = carregar_treino()
        fundo = features_do_modelo(pipeline, X_treino.sample(80, random_state=42))
        X_linha = para_X(dados[dados.ID == id_compra])
        x = features_do_modelo(pipeline, X_linha)
        modelo = pipeline.named_steps["model"]
        explainer = shap.PermutationExplainer(lambda v: modelo.predict_proba(np.asarray(v))[:, 1], fundo)
        sv = explainer(x, max_evals=2 * x.shape[1] + 1)[0]
        # Valores legíveis: depois da imputação e do feature engineering, antes do log/escala.
        legivel = X_linha
        for nome_passo, passo in pipeline.named_steps["prep"].steps:
            if nome_passo == "log_transform":
                break
            legivel = passo.transform(legivel)
        legivel = pd.DataFrame(legivel).iloc[0]
        mostrar = []
        for nome, v in zip(x.columns, x.iloc[0].values):
            if nome in legivel.index:
                r = legivel[nome]
                mostrar.append(round(float(r), 2) if isinstance(r, (int, float, np.number)) else r)
            else:  # coluna one-hot, ex.: salesperson_X
                mostrar.append("yes" if v == 1 else "no")
        sv.display_data = np.array(mostrar, dtype=object)

    base, final = float(sv.base_values), float(sv.base_values + sv.values.sum())
    st.markdown(
        f"The model starts at the **average probability ({base:.2f})**. Each feature pushes up "
        f"(red) or down (blue) until it reaches **this purchase's probability ({final:.2f})** "
        f"→ prediction **{'1 · will return' if final >= thr else '0 · will not return'}** (threshold {thr})."
    )
    plt.figure()
    shap.plots.waterfall(sv, max_display=n_feat, show=False)
    st.pyplot(plt.gcf()); plt.close()
    st.caption(
        "Read from bottom to top: E[f(X)] is the model's average, f(x) is this purchase's final value. "
        "Left of each bar is the feature's actual value for this customer (after imputation; "
        "extreme values capped at the 99th percentile). The least important ones are grouped in 'other features'."
    )


# ---------------------------------------------------------------- barra lateral
config, pipeline, threshold_modelo, run = carregar_modelo(os.path.getmtime(caminho_modelo()))
tem_regressao = caminho_regressao().is_file()
if tem_regressao:
    config_reg, artefacto_reg = carregar_regressao(os.path.getmtime(caminho_regressao()))
    pipeline_reg = artefacto_reg["pipeline"]

with st.sidebar:
    st.markdown("## 🛒 90-day repurchase")
    st.caption("Will the customer buy again within 90 days of this purchase? And if so, how much will they spend?")
    with st.container(border=True):
        st.markdown(
            f"**Classification** {type(pipeline.named_steps['model']).__name__}  \n"
            f"**Chosen threshold** {threshold_modelo}"
            + (f"  \n**Features** {int(pipeline.named_steps['select'].get_support().sum())}"
               if "select" in pipeline.named_steps else "")
        )
        if tem_regressao:
            st.markdown(
                f"**Regression (spend)** {type(pipeline_reg['model'].estimator_).__name__}  \n"
                f"**Features** {len(artefacto_reg['selected_features'])}"
            )
        else:
            st.caption("No regression model: run `python main.py` to train it.")
    ficheiro = st.file_uploader("Purchases file (test.csv format)", type="csv")
    thr = st.slider(
        "Threshold", 0.05, 0.95, threshold_modelo, 0.025, format="%.3f",
        help="Probability from which the model predicts 1 (will buy again).",
    )
    if thr != threshold_modelo:
        st.caption(f"⚠️ Different from the threshold chosen by the tuning ({threshold_modelo}).")

if ficheiro is not None:
    dados, origem = pd.read_csv(ficheiro), ficheiro.name
else:
    dados, origem = pd.read_csv(config["data"]["test_path"]), "test.csv"
dados["purchase_date"] = pd.to_datetime(dados["purchase_date"])

res = predict(dados, pipeline, config, threshold=thr)
res = res.merge(dados[["ID", "customer_id", "purchase_date"]], on="ID", how="left")
res = res[["ID", "customer_id", "purchase_date", "probability", "prediction"]]
if tem_regressao:  # gasto previsto só nas compras previstas como 1 (as outras ficam vazias)
    res = res.merge(prever_gasto(dados, res), on="ID", how="left")
else:
    res["spend"] = np.nan

st.title("90-day repurchase prediction")
st.markdown(
    f"<div class='subtitulo'>{origem} · {len(res)} purchases · {res.customer_id.nunique()} customers · "
    f"{res.purchase_date.min():%d/%m/%Y} → {res.purchase_date.max():%d/%m/%Y}</div>",
    unsafe_allow_html=True,
)

aba_prev, aba_gasto, aba_cli, aba_expl, aba_saz, aba_thr = st.tabs(
    ["📋 Predictions", "💶 Spend", "👤 Customer", "🔍 Explain", "📅 Seasonality", "🎚️ Threshold"]
)

# ---------------------------------------------------------------- previsões
with aba_prev:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Purchases", len(res))
    c2.metric("Predicted to return", f"{res.prediction.mean():.1%}")
    c3.metric("Mean probability", f"{res.probability.mean():.2f}")
    c4.metric("Borderline cases (±0.05 of threshold)", int(((res.probability - thr).abs() < 0.05).sum()))

    st.markdown("#### Probability distribution")
    hist = res.assign(
        previsao=np.where(res.prediction == 1, "Predicted 1 · returns", "Predicted 0 · does not return"),
        ini=(res.probability // 0.025) * 0.025,
    ).groupby(["ini", "previsao"], as_index=False).agg(n=("probability", "size"))
    hist["fim"] = hist.ini + 0.025
    barras = alt.Chart(hist).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3, stroke="white", strokeWidth=1).encode(
        x=alt.X("ini:Q", title="Repurchase probability", scale=alt.Scale(domain=[0, 1])),
        x2="fim:Q",
        y=alt.Y("n:Q", title="Number of purchases", stack=None),
        y2=alt.datum(0),
        color=alt.Color("previsao:N", scale=alt.Scale(
            domain=["Predicted 1 · returns", "Predicted 0 · does not return"], range=[AZUL, LARANJA])),
        tooltip=[alt.Tooltip("ini:Q", title="Probability from", format=".3f"),
                 alt.Tooltip("n:Q", title="Purchases"), alt.Tooltip("previsao:N", title="Prediction")],
    )
    linha_thr = alt.Chart(pd.DataFrame({"t": [thr]})).mark_rule(color=TEXTO2, strokeDash=[5, 4], size=1.5).encode(x="t:Q")
    texto_thr = alt.Chart(pd.DataFrame({"t": [thr]})).mark_text(
        align="left", dx=5, dy=-6, color=TEXTO2, fontSize=11).encode(x="t:Q", y=alt.value(0), text=alt.value(f"threshold {thr}"))
    grafico((barras + linha_thr + texto_thr).properties(height=260))
    st.caption(
        "Each bar = number of purchases with that probability. Right of the line the model predicts 1; "
        "purchases near the line are borderline cases (they change if the threshold changes)."
    )

    st.markdown("#### Customers at risk")
    st.caption("Purchases with the lowest probability of the customer returning within the next 90 days.")
    config_colunas = {
        "purchase_date": st.column_config.DateColumn("Date", format="DD/MM/YYYY"),
        "customer_id": st.column_config.TextColumn("Customer"),
        "probability": st.column_config.ProgressColumn("Probability", min_value=0, max_value=1, format="%.2f"),
        "prediction": st.column_config.NumberColumn("Prediction"),
        "spend": st.column_config.NumberColumn("Predicted 90-day spend", format="€%.0f"),
    }
    st.dataframe(res.sort_values("probability").head(20), hide_index=True, column_config=config_colunas)
    with st.expander("Show all predictions"):
        st.dataframe(res, hide_index=True, column_config=config_colunas)
    alvo = config["data"].get("target", "repeat_purchase_90d")
    d1, d2 = st.columns(2)
    d1.download_button(
        "⬇️ Download submission (ID, prediction)",
        res[["ID", "prediction"]].rename(columns={"prediction": alvo}).to_csv(index=False),
        file_name="submission_app.csv",
        type="primary",
    )
    if tem_regressao:
        d2.download_button(
            "⬇️ Download combined prediction (ID, prediction, spend)",
            res[["ID", "prediction", "spend"]].rename(columns={"prediction": alvo, "spend": SPEND_TARGET})
            .to_csv(index=False),
            file_name="combined_predictions_app.csv",
        )

# ---------------------------------------------------------------- gasto (regressão)
with aba_gasto:
    if not tem_regressao:
        st.info("There is no regression model yet. Run `python main.py` to train both models.")
    else:
        voltam = res.dropna(subset=["spend"])
        st.markdown("#### How much will returning customers spend?")
        st.caption(
            "For each purchase predicted as a repurchase (classification = 1), the regression estimates the total "
            "of the customer's purchases in the following 90 days. The current purchase is not included. Change the "
            "threshold in the sidebar and the set of purchases with a spend estimate changes too."
        )
        g1, g2, g3, g4 = st.columns(4)
        g1.metric("Purchases with predicted spend", len(voltam))
        g2.metric("Total predicted spend", f"€{voltam.spend.sum():,.0f}")
        g3.metric("Median per purchase", f"€{voltam.spend.median():,.0f}" if len(voltam) else "—")
        g4.metric("Highest predicted spend", f"€{voltam.spend.max():,.0f}" if len(voltam) else "—")

        if len(voltam):
            st.markdown("#### Predicted spend distribution")
            largura = 500
            dist = voltam.assign(ini=(voltam.spend // largura) * largura).groupby("ini", as_index=False).agg(
                n=("spend", "size"))
            dist["fim"] = dist.ini + largura
            barras_g = alt.Chart(dist).mark_bar(color=AQUA, cornerRadiusTopLeft=3, cornerRadiusTopRight=3,
                                                stroke="white", strokeWidth=1).encode(
                x=alt.X("ini:Q", title="Predicted 90-day spend (€)"), x2="fim:Q",
                y=alt.Y("n:Q", title="Number of purchases"), y2=alt.datum(0),
                tooltip=[alt.Tooltip("ini:Q", title="From (€)", format=",.0f"),
                         alt.Tooltip("fim:Q", title="To (€)", format=",.0f"), alt.Tooltip("n:Q", title="Purchases")],
            )
            grafico(barras_g.properties(height=260))
            st.caption(f"Each bar = purchases with predicted spend in a €{largura} range.")

            st.markdown("#### Purchases with the highest predicted spend")
            colunas_gasto = {k: config_colunas[k] for k in ["purchase_date", "customer_id", "probability", "spend"]}
            st.dataframe(voltam.sort_values("spend", ascending=False).head(20)[["ID", *colunas_gasto]],
                         hide_index=True, column_config=colunas_gasto)


# ---------------------------------------------------------------- cliente
with aba_cli:
    X_treino, y_treino = carregar_treino()
    treino = pd.DataFrame({
        "customer_id": X_treino["customer_id"].values,
        "purchase_date": pd.to_datetime(X_treino["purchase_date"]).values,
        "y": np.asarray(y_treino),
    })
    n_treino = treino.groupby("customer_id").size()
    n_fich = res.groupby("customer_id").size().sort_values(ascending=False)

    cliente = st.selectbox(
        "Customer",
        n_fich.index,
        format_func=lambda c: f"{c} · {n_fich[c]} purchases in {origem} · {n_treino.get(c, 0)} in training",
        help="Sorted by number of purchases in the file.",
    )
    h_tr = treino[treino.customer_id == cliente].copy()
    h_te = res[res.customer_id == cliente].copy()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Purchases in training", len(h_tr))
    k2.metric("Actual repurchase in training", f"{h_tr.y.mean():.0%}" if len(h_tr) else "—",
              help="% of training purchases after which the customer returned within 90 days.")
    k3.metric(f"Purchases in {origem}", len(h_te))
    k4.metric("Mean predicted probability", f"{h_te.probability.mean():.2f}")

    oof = oof_pronto("oof_cliente")
    if oof is not None:  # as linhas do oof estão alinhadas com o treino: basta filtrar o cliente
        h_tr = oof[oof.customer_id == cliente].copy()
    else:
        h_tr["probability"] = np.nan
        st.caption("Without the training predictions, the probability chart only shows the file.")

    linha = pd.concat([
        h_tr.assign(periodo="Training", resultado=np.where(h_tr.y == 1, "Returned", "Did not return")),
        h_te.assign(periodo=origem, resultado="Unknown (test)"),
    ], ignore_index=True).reindex(columns=["purchase_date", "periodo", "resultado", "probability", "spend"])
    dominio = [linha.purchase_date.min() - pd.Timedelta(days=30), linha.purchase_date.max() + pd.Timedelta(days=30)]
    eixo_x = alt.X("purchase_date:T", title=None, scale=alt.Scale(domain=dominio),
                   axis=alt.Axis(format="%Y", tickCount="year", labelAngle=0))
    dica = [alt.Tooltip("purchase_date:T", title="Date", format="%d/%m/%Y"),
            alt.Tooltip("periodo:N", title="Source"), alt.Tooltip("resultado:N", title="Actual outcome"),
            alt.Tooltip("probability:Q", title="Probability", format=".2f")]

    compras = alt.Chart(linha).mark_tick(thickness=2, size=22).encode(
        x=eixo_x, color=alt.Color("resultado:N", scale=CORES_RESULTADO), tooltip=dica,
    ).properties(height=40, title=alt.TitleParams("All purchases (colour = returned within 90 days or not)",
                                                    anchor="start", color=TEXTO2, fontSize=12, fontWeight="normal"))
    com_p = linha.dropna(subset=["probability"]).sort_values("purchase_date")
    base = alt.Chart(com_p).encode(x=eixo_x)
    prob = (
        base.mark_line(color="#bbbbbb", strokeWidth=1.5)
        .encode(y=alt.Y("probability:Q", title="Predicted probability", scale=alt.Scale(domain=[0, 1])))
        + base.mark_circle(size=70, opacity=1, stroke="white", strokeWidth=1.5).encode(
            y="probability:Q", color=alt.Color("resultado:N", scale=CORES_RESULTADO), tooltip=dica)
    )
    regra = alt.Chart(pd.DataFrame({"t": [thr]})).mark_rule(color=TEXTO2, strokeDash=[5, 4]).encode(y="t:Q")
    inicio_te = alt.Chart(pd.DataFrame({"d": [h_te.purchase_date.min()]})).mark_rule(
        color=CINZA, strokeDash=[2, 3]).encode(x="d:T")
    rotulo_te = alt.Chart(pd.DataFrame({"d": [h_te.purchase_date.min()]})).mark_text(
        align="left", dx=4, y="height", dy=-8, color=TEXTO2, fontSize=11).encode(x="d:T", text=alt.value(f"start of {origem} →"))
    prob_chart = (prob + regra + inicio_te + rotulo_te).properties(
        height=300, title=alt.TitleParams("Probability of returning within 90 days, purchase by purchase",
                                          anchor="start", color=TEXTO2, fontSize=12, fontWeight="normal"))
    grafico(alt.vconcat(compras, prob_chart, spacing=12).resolve_scale(x="shared"))
    st.caption(
        "In training, probabilities are out-of-fold: each purchase was predicted by a model that only saw "
        "earlier years (the first years have no prediction). In the file, the actual outcome is not yet known. "
        "The dashed horizontal line is the threshold."
    )

    with st.expander("This customer's purchases"):
        st.dataframe(
            linha.sort_values("purchase_date", ascending=False), hide_index=True,
            column_config={
                "purchase_date": st.column_config.DateColumn("Date", format="DD/MM/YYYY"),
                "periodo": "Source", "resultado": "Actual outcome",
                "probability": st.column_config.ProgressColumn("Probability", min_value=0, max_value=1, format="%.2f"),
                "spend": st.column_config.NumberColumn("Predicted 90-day spend", format="€%.0f"),
            },
        )

    st.markdown("#### Explain one of this customer's purchases")
    ids = h_te.sort_values("purchase_date").ID
    e1, e2 = st.columns([3, 1])
    id_c = e1.selectbox(
        "Purchase", ids, key="id_cliente",
        format_func=lambda i: f"{h_te.set_index('ID').loc[i, 'purchase_date']:%d/%m/%Y} · "
                              f"p = {h_te.set_index('ID').loc[i, 'probability']:.2f}",
    )
    n_c = e2.number_input("Number of features", 5, 20, 10, key="n_cliente")
    if st.button("Explain this purchase", key="bt_cliente"):
        explicar_compra(dados, id_c, n_c, thr)

# ---------------------------------------------------------------- explicar
with aba_expl:
    st.markdown("### 🛒 Classification: will the customer return?")
    st.markdown("#### Overall: what drives the predictions for this file")
    if st.button("Compute SHAP (≈15 s)") or st.session_state.get("shap_feito") == origem:
        st.session_state["shap_feito"] = origem
        sv = shap_global(dados)
        g1, g2 = st.columns(2)
        with g1:
            plt.figure()
            shap.plots.bar(sv, max_display=12, show=False)
            plt.title("Mean importance (|effect| on probability)", fontsize=11)
            st.pyplot(plt.gcf()); plt.close()
        with g2:
            plt.figure()
            shap.plots.beeswarm(sv, max_display=12, show=False)
            plt.title("Direction of the effect (each dot = 1 purchase)", fontsize=11)
            st.pyplot(plt.gcf()); plt.close()
        st.caption(
            "Left: features that move the probability the most, on average. Right: red = high feature value, "
            "blue = low value; right of 0 increases the repurchase probability, left of 0 decreases it. "
            "Computed on up to 300 purchases from the file."
        )

    st.divider()
    st.markdown("#### One purchase: why does this customer have this probability?")
    p1, p2 = st.columns([3, 1])
    escolha = p1.selectbox(
        "Purchase (sorted from lowest to highest probability)",
        res.sort_values("probability").ID,
        format_func=lambda i: f"{i} · customer {res.set_index('ID').loc[i, 'customer_id']} · "
                              f"p = {res.set_index('ID').loc[i, 'probability']:.2f}",
    )
    n_feat = p2.number_input("Number of features", 5, 20, 10)
    if st.button("Explain"):
        explicar_compra(dados, escolha, n_feat, thr)

    st.divider()
    st.markdown("### 💶 Regression: how much will they spend?")
    if not tem_regressao:
        st.info("There is no regression model yet. Run `python main.py` to train both models.")
    else:
        voltam = res.dropna(subset=["spend"])
        if not len(voltam):
            st.caption("No purchase is predicted to return with the current threshold.")
        else:
            st.markdown("#### Overall: what drives the predicted spend")
            if st.button("Compute SHAP", key="shap_gasto_btn") or st.session_state.get("shap_gasto") == (origem, thr):
                st.session_state["shap_gasto"] = (origem, thr)
                sv_g = shap_global_gasto(dados, tuple(voltam.ID))
                s1, s2 = st.columns(2)
                with s1:
                    plt.figure()
                    shap.plots.bar(sv_g, max_display=12, show=False)
                    plt.title("Mean importance (|effect| in €)", fontsize=11)
                    st.pyplot(plt.gcf()); plt.close()
                with s2:
                    plt.figure()
                    shap.plots.beeswarm(sv_g, max_display=12, show=False)
                    plt.title("Direction of the effect (each dot = 1 purchase)", fontsize=11)
                    st.pyplot(plt.gcf()); plt.close()
                st.caption(
                    "Left: features that move the predicted spend the most, on average, in euros. Right: red = high "
                    "feature value, blue = low value; right of 0 increases the predicted spend, left of 0 decreases "
                    f"it. Computed on up to 300 of the {len(voltam)} purchases predicted to return."
                )

            st.divider()
            st.markdown("#### One purchase: why does it have this predicted spend?")
            r1, r2 = st.columns([3, 1])
            escolha_g = r1.selectbox(
                "Purchase (sorted from highest to lowest predicted spend)",
                voltam.sort_values("spend", ascending=False).ID,
                format_func=lambda i: f"{i} · customer {voltam.set_index('ID').loc[i, 'customer_id']} · "
                                      f"€{voltam.set_index('ID').loc[i, 'spend']:,.0f}",
            )
            n_g = r2.number_input("Number of features", 3, 12, 6, key="n_gasto")
            if st.button("Explain this spend"):
                explicar_gasto(dados, escolha_g, n_g)

# ---------------------------------------------------------------- sazonalidade
with aba_saz:
    st.markdown("#### In which months do customers return most?")
    st.caption(
        "Training: actual % of purchases after which the customer returned within 90 days, by purchase month. "
        f"{origem}: mean probability predicted by the model (the actual outcome is not yet known)."
    )
    saz = treino.assign(ano=treino.purchase_date.dt.year, mes=treino.purchase_date.dt.month)
    real = saz.groupby(["ano", "mes"], as_index=False).agg(taxa=("y", "mean"), n=("y", "size"))
    real["fonte"] = "Training (actual)"
    prev = res.assign(ano=res.purchase_date.dt.year, mes=res.purchase_date.dt.month).groupby(
        ["ano", "mes"], as_index=False).agg(taxa=("probability", "mean"), n=("probability", "size"))
    prev["fonte"] = f"{origem} (predicted)"
    tab = pd.concat([real, prev], ignore_index=True)
    tab["mes_nome"] = tab.mes.map(lambda m: MESES[m - 1])
    tab["linha"] = tab.ano.astype(str) + np.where(tab.fonte.str.startswith("Training"), "", " · predicted")
    ordem_linhas = [str(a) for a in sorted(real.ano.unique())] + [f"{a} · predicted" for a in sorted(prev.ano.unique())]

    calor = alt.Chart(tab).mark_rect(cornerRadius=3, stroke="white", strokeWidth=2).encode(
        x=alt.X("mes_nome:O", sort=MESES, title=None, axis=alt.Axis(labelAngle=0, orient="top")),
        y=alt.Y("linha:O", sort=ordem_linhas, title=None),
        color=alt.Color("taxa:Q", title="Repurchase rate", scale=alt.Scale(range=RAMPA_AZUL, domain=[0.2, 1]),
                        legend=alt.Legend(format=".0%", orient="right", gradientLength=200)),
        opacity=alt.condition("datum.n >= 10", alt.value(1), alt.value(0.45)),
        tooltip=[alt.Tooltip("linha:O", title="Year"), alt.Tooltip("mes_nome:O", title="Month"),
                 alt.Tooltip("taxa:Q", title="Rate", format=".0%"), alt.Tooltip("n:Q", title="Purchases"),
                 alt.Tooltip("fonte:N", title="Source")],
    ).properties(height=alt.Step(26))
    grafico(calor)
    st.caption("Lighter, transparent cells: fewer than 10 purchases that month (unreliable).")

    st.markdown("#### Average by month (all training years)")
    por_mes = saz.groupby("mes", as_index=False).agg(taxa=("y", "mean"), n=("y", "size"))
    por_mes["mes_nome"] = por_mes.mes.map(lambda m: MESES[m - 1])
    media = saz.y.mean()
    barras_m = alt.Chart(por_mes).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, color=AZUL, width=alt.RelativeBandSize(0.7)).encode(
        x=alt.X("mes_nome:O", sort=MESES, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("taxa:Q", title="Repurchase rate", axis=alt.Axis(format=".0%"), scale=alt.Scale(domain=[0, 1])),
        tooltip=[alt.Tooltip("mes_nome:O", title="Month"), alt.Tooltip("taxa:Q", title="Rate", format=".1%"),
                 alt.Tooltip("n:Q", title="Purchases")],
    )
    linha_media = alt.Chart(pd.DataFrame({"m": [media]})).mark_rule(color=TEXTO2, strokeDash=[5, 4]).encode(y="m:Q")
    grafico((barras_m + linha_media).properties(height=260))
    st.caption(f"Dashed line = average across all months ({media:.0%}).")

# ---------------------------------------------------------------- threshold
with aba_thr:
    st.markdown("#### How the threshold changes the metrics")
    honest_f1 = config.get("tuning", {}).get("honest_f1")
    st.caption(
        f"**How the model's threshold ({threshold_modelo}) was chosen:** by the tuning, together with the "
        "hyperparameters, using only the inner folds (each candidate is scored by its F1 at the best threshold "
        "between 0.30 and 0.60; ties go to the higher threshold). It was not chosen on this chart.  \n"
        "**This chart:** out-of-fold predictions of the yearly CV (each purchase predicted by a model that only "
        "saw earlier years), with the final parameters fixed. Those parameters were chosen with all years, so "
        "these values are optimistic: use them to see how F1, precision and recall move with the threshold "
        "(the one in the sidebar), not as the model's score."
        + (f"  \n**Honest score** (nested CV, complete years 2019-2024): F1 {honest_f1}." if honest_f1 else "")
    )
    oof = oof_pronto("oof_thr")
    if oof is not None:
        ok = oof.dropna(subset=["probability"])
        y_oof, p_oof = ok.y.values, ok.probability.values
        pred = (p_oof >= thr).astype(int)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("F1", f"{f1_score(y_oof, pred):.3f}")
        m2.metric("Precision", f"{precision_score(y_oof, pred, zero_division=0):.3f}")
        m3.metric("Recall", f"{recall_score(y_oof, pred):.3f}")
        m4.metric("Predicted 1", f"{pred.mean():.1%}")

        grelha = np.round(np.arange(0.05, 0.951, 0.025), 3)
        curvas = pd.DataFrame([
            {"threshold": g, "metric": nome, "value": f(y_oof, (p_oof >= g).astype(int))}
            for g in grelha
            for nome, f in [("F1", f1_score),
                            ("Precision", lambda a, b: precision_score(a, b, zero_division=0)),
                            ("Recall", recall_score)]
        ])
        cores_m = alt.Scale(domain=["F1", "Precision", "Recall"], range=[AZUL, LARANJA, AQUA])
        linhas = alt.Chart(curvas).mark_line(strokeWidth=2).encode(
            x=alt.X("threshold:Q", title="Threshold"),
            y=alt.Y("value:Q", title=None, scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("metric:N", scale=cores_m),
            tooltip=[alt.Tooltip("threshold:Q", format=".3f"), "metric:N", alt.Tooltip("value:Q", format=".3f")],
        )
        pontos = alt.Chart(curvas).mark_circle(size=40).encode(
            x="threshold:Q", y="value:Q", color=alt.Color("metric:N", scale=cores_m), opacity=alt.value(0),
            tooltip=[alt.Tooltip("threshold:Q", format=".3f"), "metric:N", alt.Tooltip("value:Q", format=".3f")],
        )
        marcas = pd.DataFrame({"t": [threshold_modelo, thr], "nome": [f"chosen {threshold_modelo}", f"current {thr}"]})
        if thr == threshold_modelo:
            marcas = marcas.iloc[:1]
        regras = alt.Chart(marcas).mark_rule(color=TEXTO2, strokeDash=[5, 4]).encode(x="t:Q")
        rot = alt.Chart(marcas).mark_text(align="left", dx=4, y=8, color=TEXTO2, fontSize=11).encode(x="t:Q", text="nome:N")
        grafico((linhas + pontos + regras + rot).properties(height=300))

        ok = ok.assign(ano=ok.purchase_date.dt.year, pred=pred)
        por_ano = ok.groupby("ano").apply(
            lambda g: pd.Series({"F1": f1_score(g.y, g.pred), "Purchases": len(g)}), include_groups=False
        ).reset_index()
        st.markdown("#### F1 by validation year")
        st.caption("With the current threshold and the final parameters (optimistic, as above). Lighter bars: incomplete year (fewer than 300 purchases), unreliable.")
        barras_a = alt.Chart(por_ano).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, color=AZUL,
                                               width=alt.RelativeBandSize(0.6)).encode(
            x=alt.X("ano:O", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("F1:Q", scale=alt.Scale(domain=[0, 1]), title="F1"),
            opacity=alt.condition("datum.Purchases < 300", alt.value(0.45), alt.value(1)),
            tooltip=[alt.Tooltip("ano:O", title="Year"), alt.Tooltip("F1:Q", format=".3f"), alt.Tooltip("Purchases:Q")],
        )
        rot_a = barras_a.mark_text(dy=-8, color=TEXTO2, fontSize=11).encode(text=alt.Text("F1:Q", format=".3f"))
        grafico((barras_a + rot_a).properties(height=240))
