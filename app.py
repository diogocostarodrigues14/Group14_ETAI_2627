"""App local para usar e explicar o modelo de recompra a 90 dias.

Correr (na raiz do projeto):
    uv run --with streamlit streamlit run app.py

Abre em http://localhost:8501
"""

import os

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
from src.preprocessing import clean_dataset, drop_empty_rows, split_features_target
from src.temporal_split import YearlyExpandingWindowSplit

st.set_page_config(page_title="Recompra a 90 dias", page_icon="🛒", layout="wide")

# ---------------------------------------------------------------- estilo
# Cores (paleta de referência validada para daltonismo: azul, laranja, verde-água).
AZUL, LARANJA, AQUA = "#257de0", "#f47230", "#00b894"
CINZA, TEXTO2 = "#9c9c9c", "#666666"
RAMPA_AZUL = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
CORES_RESULTADO = alt.Scale(
    domain=["Voltou", "Não voltou", "Desconhecido (test)"],
    range=[AZUL, LARANJA, CINZA],
)
MESES = ["Jan", "Fev", "Mar", "Abr", "Mai", "Jun", "Jul", "Ago", "Set", "Out", "Nov", "Dez"]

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
    df, _ = drop_empty_rows(load_data(config["data"]["train_path"]), min_missing_share=0.9)
    df = clean_dataset(df, config["diagnostics"])
    X, y = split_features_target(df, config["data"], config["preprocessing"]["mnar_indicator_sources"])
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
    """Linhas cruas (formato do test.csv) -> X no formato do pipeline."""
    limpo = clean_dataset(dados, config["diagnostics"])
    X, _ = split_features_target(limpo, config["data"], config["preprocessing"]["mnar_indicator_sources"])
    return X


@st.cache_data(show_spinner="A calcular SHAP...")
def shap_global(dados):
    """SHAP de até 300 compras do ficheiro, explicadas contra 80 compras do treino."""
    X_treino, _ = carregar_treino()
    fundo = features_do_modelo(pipeline, X_treino.sample(80, random_state=42))
    x = features_do_modelo(pipeline, para_X(dados))
    x = x.sample(min(300, len(x)), random_state=42)
    modelo = pipeline.named_steps["model"]
    explainer = shap.PermutationExplainer(lambda v: modelo.predict_proba(np.asarray(v))[:, 1], fundo)
    return explainer(x, max_evals=2 * x.shape[1] + 1)


@st.cache_data(show_spinner="A calcular as previsões out-of-fold (CV por anos)... ~1 min", persist="disk")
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
    if st.button("Calcular previsões do treino (≈1 min, só da primeira vez)", key=chave):
        st.session_state["oof_ok"] = True
        return previsoes_oof(run)
    return None


def explicar_compra(dados, id_compra, n_feat, thr):
    """Gráfico em cascata (waterfall) SHAP de uma compra, com os valores reais das features."""
    with st.spinner("A calcular SHAP..."):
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
                mostrar.append("sim" if v == 1 else "não")
        sv.display_data = np.array(mostrar, dtype=object)

    base, final = float(sv.base_values), float(sv.base_values + sv.values.sum())
    st.markdown(
        f"O modelo começa na **probabilidade média ({base:.2f})**. Cada feature empurra para cima "
        f"(vermelho) ou para baixo (azul) até chegar à **probabilidade desta compra ({final:.2f})** "
        f"→ previsão **{'1 · volta a comprar' if final >= thr else '0 · não volta'}** (threshold {thr})."
    )
    plt.figure()
    shap.plots.waterfall(sv, max_display=n_feat, show=False)
    st.pyplot(plt.gcf()); plt.close()
    st.caption(
        "Lê-se de baixo para cima: E[f(X)] é a média do modelo, f(x) é o valor final desta compra. "
        "À esquerda de cada barra está o valor real da feature para este cliente (depois de imputado; "
        "valores extremos cortados no percentil 99). As menos importantes estão juntas em 'other features'."
    )


# ---------------------------------------------------------------- barra lateral
config, pipeline, threshold_modelo, run = carregar_modelo(os.path.getmtime(caminho_modelo()))

with st.sidebar:
    st.markdown("## 🛒 Recompra a 90 dias")
    st.caption("O cliente volta a comprar nos 90 dias seguintes a esta compra?")
    with st.container(border=True):
        st.markdown(
            f"**Modelo** {type(pipeline.named_steps['model']).__name__}  \n"
            f"**Run** {run}  \n"
            f"**Threshold escolhido** {threshold_modelo}"
        )
    ficheiro = st.file_uploader("Ficheiro de compras (formato do test.csv)", type="csv")
    thr = st.slider(
        "Threshold", 0.05, 0.95, threshold_modelo, 0.025,
        help="Probabilidade a partir da qual o modelo prevê 1 (volta a comprar).",
    )
    if thr != threshold_modelo:
        st.caption(f"⚠️ Diferente do threshold escolhido na CV ({threshold_modelo}).")

if ficheiro is not None:
    dados, origem = pd.read_csv(ficheiro), ficheiro.name
else:
    dados, origem = pd.read_csv(config["data"]["test_path"]), "test.csv"
dados["purchase_date"] = pd.to_datetime(dados["purchase_date"])

res = predict(dados, pipeline, config, threshold=thr)
res = res.merge(dados[["ID", "customer_id", "purchase_date"]], on="ID", how="left")
res = res[["ID", "customer_id", "purchase_date", "probability", "prediction"]]

st.title("Previsão de recompra a 90 dias")
st.markdown(
    f"<div class='subtitulo'>{origem} · {len(res)} compras · {res.customer_id.nunique()} clientes · "
    f"{res.purchase_date.min():%d/%m/%Y} → {res.purchase_date.max():%d/%m/%Y}</div>",
    unsafe_allow_html=True,
)

aba_prev, aba_cli, aba_saz, aba_expl, aba_thr = st.tabs(
    ["📋 Previsões", "👤 Cliente", "📅 Sazonalidade", "🔍 Explicar", "🎚️ Threshold"]
)

# ---------------------------------------------------------------- previsões
with aba_prev:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Compras", len(res))
    c2.metric("Previstas como recompra", f"{res.prediction.mean():.1%}")
    c3.metric("Probabilidade média", f"{res.probability.mean():.2f}")
    c4.metric("Casos duvidosos (±0.05 do threshold)", int(((res.probability - thr).abs() < 0.05).sum()))

    st.markdown("#### Distribuição das probabilidades")
    hist = res.assign(
        previsao=np.where(res.prediction == 1, "Previsto 1 · volta", "Previsto 0 · não volta"),
        ini=(res.probability // 0.025) * 0.025,
    ).groupby(["ini", "previsao"], as_index=False).agg(n=("probability", "size"))
    hist["fim"] = hist.ini + 0.025
    barras = alt.Chart(hist).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3, stroke="white", strokeWidth=1).encode(
        x=alt.X("ini:Q", title="Probabilidade de recompra", scale=alt.Scale(domain=[0, 1])),
        x2="fim:Q",
        y=alt.Y("n:Q", title="Nº de compras", stack=None),
        y2=alt.datum(0),
        color=alt.Color("previsao:N", scale=alt.Scale(
            domain=["Previsto 1 · volta", "Previsto 0 · não volta"], range=[AZUL, LARANJA])),
        tooltip=[alt.Tooltip("ini:Q", title="Probabilidade desde", format=".3f"),
                 alt.Tooltip("n:Q", title="Compras"), alt.Tooltip("previsao:N", title="Previsão")],
    )
    linha_thr = alt.Chart(pd.DataFrame({"t": [thr]})).mark_rule(color=TEXTO2, strokeDash=[5, 4], size=1.5).encode(x="t:Q")
    texto_thr = alt.Chart(pd.DataFrame({"t": [thr]})).mark_text(
        align="left", dx=5, dy=-6, color=TEXTO2, fontSize=11).encode(x="t:Q", y=alt.value(0), text=alt.value(f"threshold {thr}"))
    grafico((barras + linha_thr + texto_thr).properties(height=260))
    st.caption(
        "Cada barra = nº de compras com essa probabilidade. À direita da linha o modelo prevê 1; "
        "as compras perto da linha são os casos duvidosos (mudam se o threshold mudar)."
    )

    st.markdown("#### Clientes em risco")
    st.caption("As compras com menor probabilidade de o cliente voltar nos 90 dias seguintes.")
    config_colunas = {
        "purchase_date": st.column_config.DateColumn("Data", format="DD/MM/YYYY"),
        "customer_id": st.column_config.TextColumn("Cliente"),
        "probability": st.column_config.ProgressColumn("Probabilidade", min_value=0, max_value=1, format="%.2f"),
        "prediction": st.column_config.NumberColumn("Previsão"),
    }
    st.dataframe(res.sort_values("probability").head(20), hide_index=True, column_config=config_colunas)
    with st.expander("Ver todas as previsões"):
        st.dataframe(res, hide_index=True, column_config=config_colunas)
    st.download_button(
        "⬇️ Descarregar submissão (ID, previsão)",
        res[["ID", "prediction"]].rename(columns={"prediction": config["data"].get("target", "repeat_purchase_90d")})
        .to_csv(index=False),
        file_name="submission_app.csv",
        type="primary",
    )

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
        "Cliente",
        n_fich.index,
        format_func=lambda c: f"{c} · {n_fich[c]} compras em {origem} · {n_treino.get(c, 0)} no treino",
        help="Ordenados pelo nº de compras no ficheiro.",
    )
    h_tr = treino[treino.customer_id == cliente].copy()
    h_te = res[res.customer_id == cliente].copy()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Compras no treino", len(h_tr))
    k2.metric("Recompra real no treino", f"{h_tr.y.mean():.0%}" if len(h_tr) else "—",
              help="% das compras do treino em que o cliente voltou em 90 dias.")
    k3.metric(f"Compras em {origem}", len(h_te))
    k4.metric("Probabilidade média prevista", f"{h_te.probability.mean():.2f}")

    oof = oof_pronto("oof_cliente")
    if oof is not None:  # as linhas do oof estão alinhadas com o treino: basta filtrar o cliente
        h_tr = oof[oof.customer_id == cliente].copy()
    else:
        h_tr["probability"] = np.nan
        st.caption("Sem as previsões do treino, o gráfico de probabilidade mostra só o ficheiro.")

    linha = pd.concat([
        h_tr.assign(periodo="Treino", resultado=np.where(h_tr.y == 1, "Voltou", "Não voltou")),
        h_te.assign(periodo=origem, resultado="Desconhecido (test)"),
    ], ignore_index=True)[["purchase_date", "periodo", "resultado", "probability"]]
    dominio = [linha.purchase_date.min() - pd.Timedelta(days=30), linha.purchase_date.max() + pd.Timedelta(days=30)]
    eixo_x = alt.X("purchase_date:T", title=None, scale=alt.Scale(domain=dominio),
                   axis=alt.Axis(format="%Y", tickCount="year", labelAngle=0))
    dica = [alt.Tooltip("purchase_date:T", title="Data", format="%d/%m/%Y"),
            alt.Tooltip("periodo:N", title="Origem"), alt.Tooltip("resultado:N", title="Resultado real"),
            alt.Tooltip("probability:Q", title="Probabilidade", format=".2f")]

    compras = alt.Chart(linha).mark_tick(thickness=2, size=22).encode(
        x=eixo_x, color=alt.Color("resultado:N", scale=CORES_RESULTADO), tooltip=dica,
    ).properties(height=40, title=alt.TitleParams("Todas as compras (cor = voltou ou não em 90 dias)",
                                                    anchor="start", color=TEXTO2, fontSize=12, fontWeight="normal"))
    com_p = linha.dropna(subset=["probability"]).sort_values("purchase_date")
    base = alt.Chart(com_p).encode(x=eixo_x)
    prob = (
        base.mark_line(color="#bbbbbb", strokeWidth=1.5)
        .encode(y=alt.Y("probability:Q", title="Probabilidade prevista", scale=alt.Scale(domain=[0, 1])))
        + base.mark_circle(size=70, opacity=1, stroke="white", strokeWidth=1.5).encode(
            y="probability:Q", color=alt.Color("resultado:N", scale=CORES_RESULTADO), tooltip=dica)
    )
    regra = alt.Chart(pd.DataFrame({"t": [thr]})).mark_rule(color=TEXTO2, strokeDash=[5, 4]).encode(y="t:Q")
    inicio_te = alt.Chart(pd.DataFrame({"d": [h_te.purchase_date.min()]})).mark_rule(
        color=CINZA, strokeDash=[2, 3]).encode(x="d:T")
    rotulo_te = alt.Chart(pd.DataFrame({"d": [h_te.purchase_date.min()]})).mark_text(
        align="left", dx=4, y="height", dy=-8, color=TEXTO2, fontSize=11).encode(x="d:T", text=alt.value(f"início de {origem} →"))
    prob_chart = (prob + regra + inicio_te + rotulo_te).properties(
        height=300, title=alt.TitleParams("Probabilidade de voltar em 90 dias, compra a compra",
                                          anchor="start", color=TEXTO2, fontSize=12, fontWeight="normal"))
    grafico(alt.vconcat(compras, prob_chart, spacing=12).resolve_scale(x="shared"))
    st.caption(
        "No treino, as probabilidades são out-of-fold: cada compra foi prevista por um modelo que só viu anos "
        "anteriores (os primeiros anos não têm previsão). No ficheiro, o resultado real ainda não se sabe. "
        "A linha tracejada horizontal é o threshold."
    )

    with st.expander("Tabela das compras deste cliente"):
        st.dataframe(
            linha.sort_values("purchase_date", ascending=False), hide_index=True,
            column_config={
                "purchase_date": st.column_config.DateColumn("Data", format="DD/MM/YYYY"),
                "periodo": "Origem", "resultado": "Resultado real",
                "probability": st.column_config.ProgressColumn("Probabilidade", min_value=0, max_value=1, format="%.2f"),
            },
        )

    st.markdown("#### Explicar uma compra deste cliente")
    ids = h_te.sort_values("purchase_date").ID
    e1, e2 = st.columns([3, 1])
    id_c = e1.selectbox(
        "Compra", ids, key="id_cliente",
        format_func=lambda i: f"{h_te.set_index('ID').loc[i, 'purchase_date']:%d/%m/%Y} · "
                              f"p = {h_te.set_index('ID').loc[i, 'probability']:.2f}",
    )
    n_c = e2.number_input("Nº de features", 5, 20, 10, key="n_cliente")
    if st.button("Explicar esta compra", key="bt_cliente"):
        explicar_compra(dados, id_c, n_c, thr)

# ---------------------------------------------------------------- sazonalidade
with aba_saz:
    st.markdown("#### Em que meses é que os clientes voltam mais?")
    st.caption(
        "Treino: % real de compras em que o cliente voltou nos 90 dias seguintes, por mês da compra. "
        f"{origem}: probabilidade média prevista pelo modelo (o resultado real ainda não se sabe)."
    )
    saz = treino.assign(ano=treino.purchase_date.dt.year, mes=treino.purchase_date.dt.month)
    real = saz.groupby(["ano", "mes"], as_index=False).agg(taxa=("y", "mean"), n=("y", "size"))
    real["fonte"] = "Treino (real)"
    prev = res.assign(ano=res.purchase_date.dt.year, mes=res.purchase_date.dt.month).groupby(
        ["ano", "mes"], as_index=False).agg(taxa=("probability", "mean"), n=("probability", "size"))
    prev["fonte"] = f"{origem} (previsto)"
    tab = pd.concat([real, prev], ignore_index=True)
    tab["mes_nome"] = tab.mes.map(lambda m: MESES[m - 1])
    tab["linha"] = tab.ano.astype(str) + np.where(tab.fonte.str.startswith("Treino"), "", " · previsto")
    ordem_linhas = [str(a) for a in sorted(real.ano.unique())] + [f"{a} · previsto" for a in sorted(prev.ano.unique())]

    calor = alt.Chart(tab).mark_rect(cornerRadius=3, stroke="white", strokeWidth=2).encode(
        x=alt.X("mes_nome:O", sort=MESES, title=None, axis=alt.Axis(labelAngle=0, orient="top")),
        y=alt.Y("linha:O", sort=ordem_linhas, title=None),
        color=alt.Color("taxa:Q", title="Taxa de recompra", scale=alt.Scale(range=RAMPA_AZUL, domain=[0.2, 1]),
                        legend=alt.Legend(format=".0%", orient="right", gradientLength=200)),
        opacity=alt.condition("datum.n >= 10", alt.value(1), alt.value(0.45)),
        tooltip=[alt.Tooltip("linha:O", title="Ano"), alt.Tooltip("mes_nome:O", title="Mês"),
                 alt.Tooltip("taxa:Q", title="Taxa", format=".0%"), alt.Tooltip("n:Q", title="Compras"),
                 alt.Tooltip("fonte:N", title="Fonte")],
    ).properties(height=alt.Step(26))
    grafico(calor)
    st.caption("Células mais claras e transparentes: menos de 10 compras nesse mês (pouco fiável).")

    st.markdown("#### Média por mês (todos os anos do treino)")
    por_mes = saz.groupby("mes", as_index=False).agg(taxa=("y", "mean"), n=("y", "size"))
    por_mes["mes_nome"] = por_mes.mes.map(lambda m: MESES[m - 1])
    media = saz.y.mean()
    barras_m = alt.Chart(por_mes).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, color=AZUL, width=alt.RelativeBandSize(0.7)).encode(
        x=alt.X("mes_nome:O", sort=MESES, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("taxa:Q", title="Taxa de recompra", axis=alt.Axis(format=".0%"), scale=alt.Scale(domain=[0, 1])),
        tooltip=[alt.Tooltip("mes_nome:O", title="Mês"), alt.Tooltip("taxa:Q", title="Taxa", format=".1%"),
                 alt.Tooltip("n:Q", title="Compras")],
    )
    linha_media = alt.Chart(pd.DataFrame({"m": [media]})).mark_rule(color=TEXTO2, strokeDash=[5, 4]).encode(y="m:Q")
    grafico((barras_m + linha_media).properties(height=260))
    st.caption(f"Linha tracejada = média de todos os meses ({media:.0%}).")

# ---------------------------------------------------------------- explicar
with aba_expl:
    st.markdown("#### No geral: o que pesa nas previsões deste ficheiro")
    if st.button("Calcular SHAP (≈15 s)") or st.session_state.get("shap_feito") == origem:
        st.session_state["shap_feito"] = origem
        sv = shap_global(dados)
        g1, g2 = st.columns(2)
        with g1:
            plt.figure()
            shap.plots.bar(sv, max_display=12, show=False)
            plt.title("Importância média (|efeito| na probabilidade)", fontsize=11)
            st.pyplot(plt.gcf()); plt.close()
        with g2:
            plt.figure()
            shap.plots.beeswarm(sv, max_display=12, show=False)
            plt.title("Sentido do efeito (cada ponto = 1 compra)", fontsize=11)
            st.pyplot(plt.gcf()); plt.close()
        st.caption(
            "Esquerda: features que mais mexem na probabilidade, em média. Direita: vermelho = valor alto da "
            "feature, azul = valor baixo; à direita do 0 aumenta a probabilidade de recompra, à esquerda diminui. "
            "Calculado em até 300 compras do ficheiro."
        )

    st.divider()
    st.markdown("#### Uma compra: porque é que este cliente tem esta probabilidade")
    p1, p2 = st.columns([3, 1])
    escolha = p1.selectbox(
        "Compra (ordenadas da menor para a maior probabilidade)",
        res.sort_values("probability").ID,
        format_func=lambda i: f"{i} · cliente {res.set_index('ID').loc[i, 'customer_id']} · "
                              f"p = {res.set_index('ID').loc[i, 'probability']:.2f}",
    )
    n_feat = p2.number_input("Nº de features", 5, 20, 10)
    if st.button("Explicar"):
        explicar_compra(dados, escolha, n_feat, thr)

# ---------------------------------------------------------------- threshold
with aba_thr:
    st.markdown("#### Como o threshold muda as métricas")
    st.caption(
        "Usa as previsões out-of-fold da CV temporal (cada compra prevista por um modelo que só viu anos "
        "anteriores), com os parâmetros finais fixos, por isso é ligeiramente otimista. "
        "O threshold é o da barra lateral. "
        f"O threshold do modelo ({threshold_modelo}) foi escolhido no tuning, nas previsões da CV aninhada, "
        "e não otimizado com o modelo já treinado em todos os dados, para ser mais honesto. "
        "Por isso o pico deste gráfico pode não coincidir exatamente com ele."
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
        m4.metric("Previstos 1", f"{pred.mean():.1%}")

        grelha = np.round(np.arange(0.05, 0.951, 0.025), 3)
        curvas = pd.DataFrame([
            {"threshold": g, "métrica": nome, "valor": f(y_oof, (p_oof >= g).astype(int))}
            for g in grelha
            for nome, f in [("F1", f1_score),
                            ("Precision", lambda a, b: precision_score(a, b, zero_division=0)),
                            ("Recall", recall_score)]
        ])
        cores_m = alt.Scale(domain=["F1", "Precision", "Recall"], range=[AZUL, LARANJA, AQUA])
        linhas = alt.Chart(curvas).mark_line(strokeWidth=2).encode(
            x=alt.X("threshold:Q", title="Threshold"),
            y=alt.Y("valor:Q", title=None, scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("métrica:N", scale=cores_m),
            tooltip=[alt.Tooltip("threshold:Q", format=".3f"), "métrica:N", alt.Tooltip("valor:Q", format=".3f")],
        )
        pontos = alt.Chart(curvas).mark_circle(size=40).encode(
            x="threshold:Q", y="valor:Q", color=alt.Color("métrica:N", scale=cores_m), opacity=alt.value(0),
            tooltip=[alt.Tooltip("threshold:Q", format=".3f"), "métrica:N", alt.Tooltip("valor:Q", format=".3f")],
        )
        marcas = pd.DataFrame({"t": [threshold_modelo, thr], "nome": [f"escolhido {threshold_modelo}", f"atual {thr}"]})
        if thr == threshold_modelo:
            marcas = marcas.iloc[:1]
        regras = alt.Chart(marcas).mark_rule(color=TEXTO2, strokeDash=[5, 4]).encode(x="t:Q")
        rot = alt.Chart(marcas).mark_text(align="left", dx=4, y=8, color=TEXTO2, fontSize=11).encode(x="t:Q", text="nome:N")
        grafico((linhas + pontos + regras + rot).properties(height=300))

        ok = ok.assign(ano=ok.purchase_date.dt.year, pred=pred)
        por_ano = ok.groupby("ano").apply(
            lambda g: pd.Series({"F1": f1_score(g.y, g.pred), "Compras": len(g)}), include_groups=False
        ).reset_index()
        st.markdown("#### F1 por ano de validação")
        st.caption("Com o threshold atual. Barras mais claras: ano incompleto (menos de 300 compras), pouco fiável.")
        barras_a = alt.Chart(por_ano).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, color=AZUL,
                                               width=alt.RelativeBandSize(0.6)).encode(
            x=alt.X("ano:O", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("F1:Q", scale=alt.Scale(domain=[0, 1]), title="F1"),
            opacity=alt.condition("datum.Compras < 300", alt.value(0.45), alt.value(1)),
            tooltip=[alt.Tooltip("ano:O", title="Ano"), alt.Tooltip("F1:Q", format=".3f"), alt.Tooltip("Compras:Q")],
        )
        rot_a = barras_a.mark_text(dy=-8, color=TEXTO2, fontSize=11).encode(text=alt.Text("F1:Q", format=".3f"))
        grafico((barras_a + rot_a).properties(height=240))
