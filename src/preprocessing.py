"""
Preprocessing -- deliberately minimal for week 2.

This is intentionally the weakest part of the pipeline:
    - missing values are simply dropped (no imputation strategy)
    - categorical columns are one-hot encoded with no thought given to unseen categories or cardinality
    - a single train/test split is used (no cross-validation)

You will replace this with something better in the coming weeks.

One thing that is NOT naive, on purpose: `sensitive_attr` (race) is kept out of the model's input features entirely. It's split alongside the data so it's still available afterwards -- not to train on, but to check whether the model treats different groups differently. See src/evaluate.py:fairness_report.
"""

from logging import config

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit, train_test_split
from sklearn.preprocessing import (
    OneHotEncoder, OrdinalEncoder, StandardScaler, MinMaxScaler, RobustScaler,
)
from category_encoders import CountEncoder
from sklearn.model_selection import train_test_split
# Adiciona isto no topo do ficheiro onde está o teu build_preprocessor
from src.custom_transformers import (
    CustomerRepurchaseRate,
    ImputadorTemporalAvancado,
    LogTransformer,
    PercentileCapper,
    TemporalTargetEncoder,
)

def empty_row_share(df: pd.DataFrame, columns: list) -> pd.Series:
    return df[columns].isna().mean(axis=1)

def empty_row_threshold_check(df: pd.DataFrame, columns: list, thresholds=(0.5, 0.7, 0.8, 0.9, 0.95, 1.0)) -> pd.DataFrame:
    """How many rows are removed at each threshold. A plateau around the chosen value means the rule is not fragile."""
    share = empty_row_share(df, columns)
    return pd.DataFrame({"min_missing_share": thresholds, "rows": [int((share >= t).sum()) for t in thresholds]})

def drop_empty_rows(df: pd.DataFrame, columns: list = None, min_missing_share: float = 0.9):
    cols = columns if columns is not None else df.columns.tolist()
    mask = empty_row_share(df, cols) >= min_missing_share
    return df.loc[~mask].reset_index(drop=True), int(mask.sum())


def make_absolute(df: pd.DataFrame, columns: list):
    out = df.copy()
    for col in [c for c in columns if c in df.columns]:
        out[col] = out[col].abs()
    return out


def flag_invalid_values(df: pd.DataFrame, rules: dict) -> pd.DataFrame:
    """
    Applies a dict of {column: {"min": ..., "max": ...}} domain rules (either bound is
    optional) and converts violations to NaN **in place** on `df`. An "impossible but
    not missing" value (an age of -3, a COMPAS decile score of 15) counts as missing
    once this runs -- `.isna()` alone would never have caught it.

    Returns a small report: how many violations were found per column.
    """
    report_rows = []
    for column, bounds in rules.items():
        if column not in df.columns:
            continue
        numeric = pd.to_numeric(df[column], errors="coerce")
        lower_ok = numeric >= bounds["min"] if "min" in bounds else pd.Series(True, index=numeric.index)
        upper_ok = numeric <= bounds["max"] if "max" in bounds else pd.Series(True, index=numeric.index)
        violations = numeric.notna() & ~(lower_ok & upper_ok)
        report_rows.append({"column": column, "rule": bounds, "violations": int(violations.sum())})
        df.loc[violations, column] = np.nan
    return pd.DataFrame(report_rows)

def flag_coherence_violations(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    # prior_max_purchase_value
    if "prior_max_purchase_value" in out.columns:
        bad_max = pd.Series(False, index=out.index)
        if "prior_total_spend" in out.columns:
            bad_max |= (out["prior_max_purchase_value"] > out["prior_total_spend"] + 0.01)
        if "prior_mean_purchase_value" in out.columns:
            bad_max |= (out["prior_max_purchase_value"] < out["prior_mean_purchase_value"] - 0.01)
        bad_max &= out["prior_max_purchase_value"].notna()
        out.loc[bad_max, "prior_max_purchase_value"] = np.nan

    # spend_365d
    if "spend_365d" in out.columns and "prior_total_spend" in out.columns:
        bad_spend = (out["spend_365d"] > out["prior_total_spend"] + 0.01) & out["spend_365d"].notna()
        out.loc[bad_spend, "spend_365d"] = np.nan

    return out


def apply_log_transform(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    out = df.copy()
    for col in columns:
        if col in out.columns:
            out[col] = np.log1p(out[col])
    return out

def clean_dataset(df: pd.DataFrame, diagnostics_config: dict) -> pd.DataFrame:
    """
    Applies this week's diagnosis: category cleanup, domain-rule/placeholder -> NaN
    conversion, de-duplication, and redundant-column removal. Target-agnostic -- safe
    to call on label-free inference data, since none of this depends on a target column.
    """
    out = df.copy()

    out['purchase_date'] = pd.to_datetime(out['purchase_date'], format='%Y-%m-%d', errors='coerce')
    out = out.sort_values('purchase_date') 
    out = out.reset_index(drop=True)

    out = make_absolute(out, diagnostics_config.get("abs_columns", []))

    flag_invalid_values(out, diagnostics_config.get("validity_rules", {}))

    columns_to_drop = [c for c in diagnostics_config.get("redundant_columns", []) if c in out.columns]
    out = out.drop(columns=columns_to_drop)

    return out

def drop_duplicate_rows(df: pd.DataFrame, id_column: str = None) -> pd.DataFrame:
    """
    TRAINING DATA ONLY (week 4). Drops exact duplicate rows and repeated ids (keeping
    the first), so the same person can't be counted twice -- or land in both the
    development and the locked test set. Must run *before* `split_dev_test()`.

    Never call this on data you're predicting for: every row there needs a prediction.
    """
    out = df.drop_duplicates()
    if id_column and id_column in out.columns:
        out = out.drop_duplicates(subset=id_column, keep="first")
    return out

def add_new_customer_flag(df: pd.DataFrame, columns: list, name: str):
    """1 when ALL `columns` (customer-history statistics) are missing at the same time = new customer; else 0.
    Row-wise, so it is safe to apply to train and test alike. No other column gets a flag."""
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"history columns not in dataframe: {missing}")
    out = df.copy()
    out[name] = out[columns].isna().all(axis=1).astype(int)
    return out

def add_single_purchase_flag(df: pd.DataFrame, new_customer_flag: str, std_col: str, name: str) -> pd.DataFrame:
    """1 quando o cliente NÃO é novo mas tem std_col em NaN (teve apenas 1 compra anterior); senão 0."""
    out = df.copy()
    if std_col not in out.columns or new_customer_flag not in out.columns:
        return out
    out[name] = ((out[new_customer_flag] == 0) & out[std_col].isna()).astype(int)
    return out

def two_purchase_flag( df: pd.DataFrame, new_customer_flag: str, single_purchase_flag: str, std_col: str, name: str) -> pd.DataFrame:
    """Flag rows with missing gap-interval std after excluding new/single-purchase customers."""
    required = [new_customer_flag, single_purchase_flag, std_col]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise KeyError(f"columns not in dataframe: {missing}")

    out = df.copy()
    out[name] = (
        out[new_customer_flag].eq(0) & out[single_purchase_flag].eq(0) & out[std_col].isna()).astype(int)
    return out


def split_features_target(df: pd.DataFrame, data_config: dict, mnar_indicator_sources: list):
    """
    Add history flags and residual missingness indicators, then split features and target.
    `y` is `None` when called on label-free inference data.
    """
    target = data_config["target"]
    drop_columns = data_config.get("drop_columns", [])

    history_flag_config = data_config.get("history_flag", {})
    new_flag_name = history_flag_config.get("name", "new_customer_flag")
    single_flag_config = data_config.get("single_purchase_flag", {})
    single_flag_name = single_flag_config.get("name", "single_purchase_flag")
    two_flag_config = data_config["two_purchase_flag"]

    df = add_new_customer_flag(df, history_flag_config.get("columns", []), new_flag_name)
    df = add_single_purchase_flag(df, new_flag_name, single_flag_config.get("std_column"), single_flag_name)
    two_flag_name = two_flag_config["name"]
    df = two_purchase_flag(df,new_flag_name,single_flag_name,two_flag_config["std_column"],two_flag_name)

    missing_sources = list(dict.fromkeys(mnar_indicator_sources))
    missing_columns = [column for column in missing_sources if column not in df.columns]
    if missing_columns:
        raise KeyError(f"missing-indicator source columns not in dataframe: {missing_columns}")

    unexplained_missing_rows = (df[new_flag_name].eq(0) & df[single_flag_name].eq(0) & df[two_flag_name].eq(0))
    for column in missing_sources:
        df[f"{column}_was_missing"] = (df[column].isna() & unexplained_missing_rows).astype(int)
    y = df[target] if target in df.columns else None

    always_drop = set(drop_columns) | {target}
    feature_cols = [c for c in df.columns if c not in always_drop]
    X = df[feature_cols]
    return X, y 


_SCALERS = {"none": "passthrough", "standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}
_ENCODERS = {
    "onehot": lambda seed: OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    "ordinal": lambda seed: OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
    "count": lambda seed: CountEncoder(handle_unknown=0, handle_missing=0),
    "target": lambda seed: TemporalTargetEncoder(),
}

def build_preprocessor(preprocessing_config: dict) -> ColumnTransformer:
    """
    Factory: builds a leak-safe ColumnTransformer for the chosen encoder/scaler pair --
    read from `config.yaml`'s `preprocessing` section (chosen there, not hardcoded
    here). Every encoder tolerates unseen
    categories at transform time. Nothing is fit here: fitting happens later, on the
    training part of each CV fold only, because this object is placed *inside* the
    model's sklearn Pipeline (see main.py).
    """
    encoder_name = preprocessing_config["encoder"]
    scaler_name = preprocessing_config["scaler"]
    numeric_features = preprocessing_config["numeric_features"]
    categorical_features = preprocessing_config["categorical_features"]
    mnar_indicator_sources = preprocessing_config.get("mnar_indicator_sources", [])
    imputation = preprocessing_config.get("imputation", {})

    scaler_factory = _SCALERS[scaler_name]
    scaler = scaler_factory() if callable(scaler_factory) else scaler_factory
    seed = preprocessing_config.get("random_state")
    if encoder_name == "target":
        encoder = _ENCODERS[encoder_name](seed)
    else:
        encoder = _ENCODERS[encoder_name](seed)

    numeric_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy=imputation.get("numeric_strategy", "median"))),
        ("scale", scaler),
    ])
    categorical_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy=imputation.get("categorical_strategy", "most_frequent"))),
        ("encode", encoder),
    ])

    indicator_cols = [f"{c}_was_missing" for c in mnar_indicator_sources]

    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features),
        ("indicators", "passthrough", indicator_cols),
    ])

def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if "purchase_date" in df.columns:
        date = pd.to_datetime(df["purchase_date"], errors="coerce")
        df["purchase_month"] = date.dt.month
        df["purchase_quarter"] = date.dt.quarter
        df["purchase_day_of_week"] = date.dt.day_name()
        day_of_month = date.dt.day
        days_in_month = date.dt.days_in_month
        df["is_month_boundary"] = (
            day_of_month.le(5) | day_of_month.ge(days_in_month - 4)
        ).fillna(False).astype(int)

    required = {
        "days_since_previous_purchase",
        "prior_mean_gap_days",
        "purchase_count_90d",
        "purchase_count_365d",
        "spend_90d",
        "spend_180d",
        "Total a Pagar",
        "prior_mean_purchase_value",
        "commercial_zone",
        "transport_method",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise KeyError(f"Cannot create engineered features; columns not found: {missing}")

    recency_ratio = df["days_since_previous_purchase"].div(
        df["prior_mean_gap_days"].replace(0, np.nan)
    )
    if "new_customer_flag" in df.columns:
        recency_ratio = recency_ratio.mask(df["new_customer_flag"].eq(1), -1)
    df["recency_to_mean_gap_ratio"] = recency_ratio.fillna(-1)

    older_purchase_count = df["purchase_count_365d"] - df["purchase_count_90d"]
    older_purchase_rate = older_purchase_count.where(older_purchase_count >= 0) / 275
    recent_purchase_rate = df["purchase_count_90d"] / 90
    df["purchase_rate_recent_vs_older_log_diff"] = (
        np.log1p(recent_purchase_rate) - np.log1p(older_purchase_rate)
    )

    spend_180d_denominator = df["spend_180d"].mask(
        df["spend_180d"].eq(0),
        1,
    )
    df["spend_recent_share_90d"] = df["spend_90d"].div(
        spend_180d_denominator
    )

    df["zone_transport_method"] = (
        df["commercial_zone"].astype("string").fillna("missing")
        + "__"
        + df["transport_method"].astype("string").fillna("missing")
    )

    return df


class FeatureEngineeringTransformer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Feature engineering requires a pandas DataFrame.")
        return add_engineered_features(X)


def build_preprocessor2(preprocessing_config: dict) -> Pipeline:
    
    # 1. Ler as configurações do YAML
    encoder_name = preprocessing_config["encoder"]
    scaler_name = preprocessing_config["scaler"]
    numeric_features = preprocessing_config["numeric_features"]
    mnar_indicator_sources = preprocessing_config.get("mnar_indicator_sources", [])
    indicator_features = [f"{column}_was_missing" for column in mnar_indicator_sources]
    numeric_features = list(dict.fromkeys([*numeric_features, *indicator_features]))
    categorical_features = preprocessing_config["categorical_features"]
    categorical_encoders = preprocessing_config.get("categorical_encoders", {})
    
    # Ler as nossas novas estratégias
    estrategias_imputacao = preprocessing_config.get("imputation_strategies", {})

    # Taxa histórica de recompra do cliente (criada no 1.º passo do pipeline).
    repurchase_config = preprocessing_config.get("customer_repurchase_rate", {})
    repurchase_column = "customer_repurchase_rate_90d"
    conditional_imputation = preprocessing_config.get("conditional_imputation", {})
    percentile_cap = preprocessing_config.get("percentile_cap", {})
    cap_columns = percentile_cap.get("columns", [])
    # Qual é a coluna que identifica o cliente? (Ajusta se no teu código for 'customer_id')
    coluna_cliente = preprocessing_config.get("customer_column", "customer_id")
    log_columns = preprocessing_config.get("log_transform_columns", [])

    # 2. Instanciar Motores (Scaler e Encoders)
    scaler_factory = _SCALERS[scaler_name]
    scaler = scaler_factory() if callable(scaler_factory) else scaler_factory
    seed = preprocessing_config.get("random_state", 42)

    # 3. O ColumnTransformer original 
    # ATENÇÃO: Retirámos o SimpleImputer daqui, porque a nossa classe trata disso ANTES!
    numeric_pipeline = Pipeline([
        ("scale", scaler)
    ])

    encoder_features = {}
    assigned_features = set()
    for name, features in categorical_encoders.items():
        if name not in _ENCODERS:
            raise ValueError(f"Unknown categorical encoder: {name}. Options: {list(_ENCODERS)}")
        if not isinstance(features, list):
            raise TypeError(f"preprocessing.categorical_encoders.{name} must be a list.")
        duplicates = assigned_features.intersection(features)
        if duplicates:
            raise ValueError(f"Categorical features assigned to multiple encoders: {sorted(duplicates)}")
        unknown_features = set(features) - set(categorical_features)
        if unknown_features:
            raise ValueError(f"Encoder '{name}' references non-categorical features: {sorted(unknown_features)}")
        encoder_features[name] = features
        assigned_features.update(features)

    fallback_features = [feature for feature in categorical_features if feature not in assigned_features]
    if fallback_features:
        if encoder_name not in _ENCODERS:
            raise ValueError(f"Unknown categorical encoder: {encoder_name}. Options: {list(_ENCODERS)}")
        encoder_features.setdefault(encoder_name, []).extend(fallback_features)

    transformers = [("numeric", numeric_pipeline, numeric_features)]
    for name, features in encoder_features.items():
        if features:
            transformers.append((
                f"categorical_{name}",
                Pipeline([("encode", _ENCODERS[name](seed))]),
                features,
            ))

    col_transformer = ColumnTransformer(transformers, remainder='drop')

    # 4. A Pipeline Mestra (A Magia acontece aqui)
    # Primeiro passo: taxa de recompra (precisa do customer_id, da data e do target).
    preprocessing_steps = [(
        "taxa_recompra",
        CustomerRepurchaseRate(
            customer_column=coluna_cliente,
            lag_days=repurchase_config.get("lag_days", 90),
            output_column=repurchase_column,
        ),
    )]
    if cap_columns:
        preprocessing_steps.append((
            "percentile_cap",
            PercentileCapper(
                columns=cap_columns,
                quantile=percentile_cap.get("quantile", 0.99),
            ),
        ))

    preprocessing_steps.append(
        # Imputação Temporal (precisa do ID do cliente vivo)
        ("imputacao_inteligente", ImputadorTemporalAvancado(
            dicionario_estrategias=estrategias_imputacao,
            coluna_cliente=coluna_cliente,
            new_customer_flag_column=conditional_imputation.get(
                "new_customer_flag_column"
            ),
            zero_columns_when_new_customer=conditional_imputation.get(
                "zero_when_new_customer",
                [],
            ),
            values_when_new_customer=conditional_imputation.get(
                "values_when_new_customer",
                {},
            ),
        ))
    )

    if preprocessing_config.get("add_engineered_features", False):
        preprocessing_steps.append(
            ("feature_engineering", FeatureEngineeringTransformer())
        )

    preprocessing_steps.extend([
        # Log transform — depois da imputação, sem NaNs
        ("log_transform", LogTransformer(columns=log_columns)),

        # Escalar, Encodar e fazer DROP ao ID do cliente
        ("transformacoes", col_transformer)
    ])
    final_pipeline = Pipeline(preprocessing_steps)

    return final_pipeline


def split_dev_test(X, y, extras, test_size: float, random_state: int):
    """
    Sets the final test set aside (week 4 -- replaces week 2/3's `split_train_test`).

    Stratified split of X, y and the extras frame (race/score_text, kept for the fairness
    report) together, so all three stay row-aligned. Returns a *development* set and a
    *locked test set*:
      - development set: everything we're allowed to learn from and compare models on.
        Cross-validation (src/evaluate.py) splits it again into train/validation folds.
      - locked test set: never used to fit, tune, compare or choose anything. Its size and seed live in config.yaml's `test_set` section and are never changed after today.
    """
    X_dev, X_test, y_dev, y_test, extras_dev, extras_test = train_test_split(
        X, y, extras, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_dev, X_test, y_dev, y_test, extras_dev, extras_test
