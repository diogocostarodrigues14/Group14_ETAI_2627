import yaml, pandas as pd, numpy as np, sys
sys.path.insert(0, '.')
from src.data import load_data
from src.preprocessing import (clean_dataset, drop_empty_rows, drop_duplicate_rows,
                                add_engineered_features, split_features_target)
from src.custom_transformers import ImputadorTemporalAvancado

with open('config.yaml') as f:
    cfg = yaml.safe_load(f)

df = load_data(cfg['data']['train_path'])
df, _ = drop_empty_rows(df, min_missing_share=0.9)
df = clean_dataset(df, cfg['diagnostics'])
df = drop_duplicate_rows(df, id_column=cfg['data'].get('id_column'))
if cfg['preprocessing'].get('add_engineered_features'):
    df = add_engineered_features(df)

mnar = cfg['preprocessing'].get('mnar_indicator_sources', [])
X, y = split_features_target(df, cfg['data'], mnar)

estrategias = cfg['preprocessing'].get('imputation_strategies', {})
imp = ImputadorTemporalAvancado(dicionario_estrategias=estrategias, coluna_cliente='customer_id')
X_imp = imp.fit_transform(X, y)

# Colunas com NaN (antes) + as cobertas pelo fallback global
todas_com_nan = set(X.columns[X.isna().any()])
todas_com_estrategia = set(estrategias.keys())
cobertas_por_fallback = todas_com_nan - todas_com_estrategia

print("=" * 80)
print("ESTRATEGIAS DE IMPUTACAO — DETALHE POR VARIAVEL")
print("=" * 80)

# --- GRUPO 1: Dicionário explícito ---
print("\n--- ESTRATEGIAS EXPLICITAS (config.yaml > imputation_strategies) ---\n")
for col, strat in estrategias.items():
    if col not in X.columns:
        print(f"  ⚠  {col:<35s} NAO EXISTE no DataFrame (ignorada)\n")
        continue

    nan_count = X[col].isna().sum()
    dtype = str(X[col].dtype)

    if nan_count == 0:
        print(f"  ○  {col:<35s} 0 NaNs — estrategia '{strat}' nao necessaria\n")
        continue

    pct = nan_count / len(X) * 100
    vals_before = X[col].dropna()
    vals_after  = X_imp[col]

    print(f"  ● {col}")
    print(f"      dtype       : {dtype}")
    print(f"      NaN antes   : {nan_count} ({pct:.1f}% das linhas)")
    print(f"      Estrategia  : {strat}")

    if strat == 'expanding_mean':
        print(f"      Como funciona: para cada linha NaN, usa a media acumulada das")
        print(f"                     compras ANTERIORES do mesmo cliente (sem lookahead).")
        print(f"                     Se o cliente e novo, usa a media global do treino.")
        print(f"      Media global treino : {imp.medias_finais_treino_.get(col, 'N/A'):.4f}")
        # amostra do que foi imputado
        imputados = X_imp[col][X[col].isna()]
        print(f"      Valores imputados   : min={imputados.min():.3f}  "
              f"median={imputados.median():.3f}  max={imputados.max():.3f}")

    elif strat == 'zero':
        print(f"      Como funciona: NaN significa ausencia de actividade → preenche com 0")

    elif isinstance(strat, (int, float)):
        print(f"      Como funciona: preenche com o valor fixo {strat}")
        print(f"      Interpretacao: valor sentinel (ex: -1 = 'impossivel calcular std com 1 compra')")

    elif isinstance(strat, str):
        print(f"      Como funciona: preenche com a string '{strat}'")
        print(f"      Interpretacao: categoria especial para dados em falta")

    # distribuicao final
    print(f"      Distrib. final      : min={vals_after.min():.3f}  "
          f"median={float(np.median(pd.to_numeric(vals_after, errors='coerce').dropna())):.3f}  "
          f"max={vals_after.max():.3f}" if pd.api.types.is_numeric_dtype(vals_after)
          else f"      Valores unicos apos : {vals_after.value_counts().head(5).to_dict()}")
    print()

# --- GRUPO 2: Fallback automático ---
if cobertas_por_fallback:
    print("\n--- FALLBACK AUTOMATICO (mediana/moda do treino — sem estrategia explicita) ---\n")
    for col in sorted(cobertas_por_fallback):
        nan_count = X[col].isna().sum()
        fallback_val = imp.valores_fallback_treino_.get(col, 'N/A')
        dtype = str(X[col].dtype)
        print(f"  ● {col}")
        print(f"      dtype       : {dtype}")
        print(f"      NaN antes   : {nan_count} ({nan_count/len(X)*100:.1f}%)")
        if pd.api.types.is_numeric_dtype(X[col]):
            print(f"      Estrategia  : mediana do treino")
        else:
            print(f"      Estrategia  : moda do treino (valor mais frequente)")
        print(f"      Valor usado : {fallback_val!r}")
        print(f"      Sugestao    : adicionar ao imputation_strategies no config.yaml")
        print()
