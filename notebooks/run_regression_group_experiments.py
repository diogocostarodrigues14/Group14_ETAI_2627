from pathlib import Path
import sys, json, warnings
import numpy as np
import pandas as pd
import yaml
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler, OneHotEncoder
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR if (SCRIPT_DIR / 'config.yaml').exists() else (SCRIPT_DIR.parent if (SCRIPT_DIR.parent / 'config.yaml').exists() else SCRIPT_DIR)
RESULTS_DIR = PROJECT_ROOT / 'results' / 'regression_group_experiments'
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
GROUP_CONFIG_PATH = (SCRIPT_DIR / 'regression_group_preprocessing_config.yaml' if (SCRIPT_DIR / 'regression_group_preprocessing_config.yaml').exists() else SCRIPT_DIR / 'config_group.yaml')
TRANSFORMER_PATH = (SCRIPT_DIR / 'custom_transformers_group.py' if (SCRIPT_DIR / 'custom_transformers_group.py').exists() else SCRIPT_DIR / 'src' / 'custom_transformers_group.py')
import importlib.util
_group_spec = importlib.util.spec_from_file_location('custom_transformers_group', TRANSFORMER_PATH)
_group_module = importlib.util.module_from_spec(_group_spec)
_group_spec.loader.exec_module(_group_module)
ImputadorTemporalAvancado = _group_module.ImputadorTemporalAvancado
PercentileCapper = _group_module.PercentileCapper
LogTransformer = _group_module.LogTransformer

# Constants and preprocessing helpers copied exactly from Marin's regression branch snapshot.
SPEND_TARGET = "spend_next_90d"
LABEL_WINDOW = pd.Timedelta(days=90)
TUNING_YEARS = (2021, 2022)
VALIDATION_START = pd.Timestamp("2023-01-01")
HOLDOUT_START = pd.Timestamp("2024-01-01")
MODEL_FEATURES = (
    "Total a Pagar", "Custo", "N_ Detalhes", "invoice_count_current_purchase",
    "days_since_previous_purchase", "customer_tenure_days", "prior_purchase_count",
    "purchase_count_30d", "purchase_count_90d", "purchase_count_180d",
    "spend_30d", "spend_90d", "spend_180d",
)
ANNUAL_INPUTS = [*MODEL_FEATURES, "spend_365d", "prior_total_spend"]
FEATURE_BLOCKS_TO_DROP = {
    "All predictors": set(),
    "Without current basket": set(MODEL_FEATURES[:4]),
    "Reduced rolling history": {"spend_30d", "purchase_count_30d", "purchase_count_180d"},
}

def load_spend_data(path):
    df = pd.read_csv(path)
    df["purchase_date"] = pd.to_datetime(df["purchase_date"], format="%Y-%m-%d", errors="coerce")
    return df

def spend_splits(data):
    dates=data["purchase_date"]
    validation_cutoff=VALIDATION_START-LABEL_WINDOW
    holdout_cutoff=HOLDOUT_START-LABEL_WINDOW
    return {
      "Development training":data.loc[dates.lt(validation_cutoff)],
      "Gap before validation":data.loc[dates.between(validation_cutoff,VALIDATION_START,inclusive="left")],
      "Development validation":data.loc[dates.between(VALIDATION_START,holdout_cutoff,inclusive="left")],
      "Gap before final holdout":data.loc[dates.between(holdout_cutoff,HOLDOUT_START,inclusive="left")],
      "Final holdout":data.loc[dates.ge(HOLDOUT_START)],
    }

def spend_tuning_folds(training_rows):
    dates=training_rows["purchase_date"]; folds={}
    for year in TUNING_YEARS:
      start=pd.Timestamp(year,1,1); end=pd.Timestamp(year+1,1,1)-LABEL_WINDOW
      folds[year]=(training_rows.loc[dates.lt(start-LABEL_WINDOW)],training_rows.loc[dates.between(start,end,inclusive="left")])
    return folds

def clean_spend_inputs(X):
    return X.assign(days_since_previous_purchase=X["days_since_previous_purchase"].mask(X["days_since_previous_purchase"].lt(0)))

def mask_billion_euro_values(X):
    out=X.copy()
    for c in ["spend_365d","prior_mean_purchase_value"]:
      if c in out: out[c]=out[c].mask(out[c].eq(1_000_000_000))
    return out

def mask_inconsistent_annual_spend(X):
    annual=X["spend_365d"]
    invalid=annual.lt(0)|annual.lt(X["spend_180d"]-0.01)|annual.gt(X["prior_total_spend"]+0.01)
    return X.drop(columns="prior_total_spend").assign(spend_365d=annual.mask(invalid))

def marin_fit_predict(train_rows, valid_rows, inputs, alpha=100.0):
    Xtr=mask_inconsistent_annual_spend(mask_billion_euro_values(clean_spend_inputs(train_rows[inputs].copy())))
    Xva=mask_inconsistent_annual_spend(mask_billion_euro_values(clean_spend_inputs(valid_rows[inputs].copy())))
    # The helper prior_total_spend is removed by the consistency check; use original function order.
    pipe=Pipeline([("impute",SimpleImputer(strategy="median",add_indicator=True)),("scale",StandardScaler()),("ridge",Ridge(alpha=alpha))])
    pipe.fit(Xtr,train_rows[SPEND_TARGET])
    return pd.Series(pipe.predict(Xva).clip(0,None),index=valid_rows.index)

def spend_metrics(actual,pred):
    err=pred-actual; return {"MAE":mean_absolute_error(actual,pred),"RMSE":mean_squared_error(actual,pred)**.5,"R2":r2_score(actual,pred)}

with GROUP_CONFIG_PATH.open(encoding='utf-8') as f:
    GROUP_CONFIG = yaml.safe_load(f)
DIAG = GROUP_CONFIG['diagnostics']
PREP = GROUP_CONFIG['preprocessing']
DATA_CFG = GROUP_CONFIG['data']
HISTORY_COLS = DATA_CFG['history_flag']['columns']
SINGLE_STD = DATA_CFG['single_purchase_flag']['std_column']
TWO_STD = DATA_CFG['two_purchase_flag']['std_column']
MNAR_SOURCES = PREP.get('mnar_indicator_sources', [])


def load_data():
    project_config_path = PROJECT_ROOT / 'config.yaml'
    if project_config_path.exists():
        with project_config_path.open(encoding='utf-8') as f:
            project_config = yaml.safe_load(f)
        train_path = PROJECT_ROOT / project_config['data']['train_path']
    else:
        train_path = SCRIPT_DIR / 'train.csv'
    df = load_spend_data(train_path)
    # Match Marin's target population and date eligibility exactly.
    df = df.loc[df['repeat_purchase_90d'].eq(1) & df[SPEND_TARGET].notna()].copy()
    return df.sort_values('purchase_date', kind='stable').reset_index(drop=True)


def make_folds(data):
    # Build exactly the same development periods as Marin, with a 90-day purge.
    development = data.loc[data['purchase_date'].lt(HOLDOUT_START - LABEL_WINDOW)].copy()
    dates = development['purchase_date']
    folds = {}
    for year in range(2017, 2024):
        start = pd.Timestamp(year, 1, 1)
        end = pd.Timestamp(year + 1, 1, 1) - LABEL_WINDOW
        tr = development.loc[dates.lt(start - LABEL_WINDOW)].copy()
        va = development.loc[dates.between(start, end, inclusive='left')].copy()
        if len(tr) and len(va): folds[year] = (tr, va)
    # Marin's 2021-22 tuning folds from the pre-2023 development training subset.
    splits = spend_splits(data)
    tuning = spend_tuning_folds(splits['Development training'])
    return folds, tuning, splits


def group_clean_and_flags(rows):
    """Apply group-compatible row cleaning while retaining regression predictors."""
    X = rows.drop(columns=[SPEND_TARGET, 'repeat_purchase_90d'], errors='ignore').copy()
    X['purchase_date'] = pd.to_datetime(X['purchase_date'], errors='coerce')
    X = X.sort_values('purchase_date', kind='stable').reset_index(drop=True)
    # Group diagnostics: absolute monetary columns and domain validity checks.
    for col in DIAG.get('abs_columns', []):
        if col in X.columns:
            X[col] = pd.to_numeric(X[col], errors='coerce').abs()
    for col, bounds in DIAG.get('validity_rules', {}).items():
        if col in X.columns:
            vals = pd.to_numeric(X[col], errors='coerce')
            bad = pd.Series(False, index=X.index)
            if 'min' in bounds: bad |= vals.lt(bounds['min'])
            if 'max' in bounds: bad |= vals.gt(bounds['max'])
            X.loc[bad, col] = np.nan
    # Keep Marin's billion-euro and annual-spend consistency rules, plus negative recency cleanup.
    X = mask_billion_euro_values(X)
    # Keep prior_total_spend temporarily: group percentile capping uses it, while
    # Marin's annual-spend consistency rule uses it only as a validation helper.
    annual = pd.to_numeric(X['spend_365d'], errors='coerce')
    invalid_annual = (annual.lt(0) | annual.lt(X['spend_180d'] - 0.01) | annual.gt(X['prior_total_spend'] + 0.01))
    X['spend_365d'] = annual.mask(invalid_annual)
    X = clean_spend_inputs(X)
    # Group's three history-state flags, calculated before imputation.
    X['new_customer_flag'] = X[HISTORY_COLS].isna().all(axis=1).astype(int)
    X['single_purchase_flag'] = ((X['new_customer_flag'].eq(0)) & X[SINGLE_STD].isna()).astype(int)
    X['two_purchase_flag'] = (
        X['new_customer_flag'].eq(0) & X['single_purchase_flag'].eq(0) & X[TWO_STD].isna()
    ).astype(int)
    unexplained = X['new_customer_flag'].eq(0) & X['single_purchase_flag'].eq(0) & X['two_purchase_flag'].eq(0)
    for col in MNAR_SOURCES:
        X[f'{col}_was_missing'] = (X[col].isna() & unexplained).astype(int)
    return X


GROUP_STRATEGIES = dict(PREP.get('imputation_strategies', {}))
CONDITIONAL = PREP.get('conditional_imputation', {})
CAP_CFG = PREP.get('percentile_cap', {})
LOG_COLUMNS = PREP.get('log_transform_columns', [])
GROUP_ENGINEERED = [
    'recency_to_mean_gap_ratio',
    'purchase_rate_recent_vs_older_log_diff',
    'spend_recent_share_90d',
    'purchase_month',
    'purchase_quarter',
    'is_month_boundary',
]
GROUP_FLAGS = ['new_customer_flag', 'single_purchase_flag', 'two_purchase_flag'] + [f'{c}_was_missing' for c in MNAR_SOURCES]


def add_group_engineered(X):
    out = X.copy()
    date = pd.to_datetime(out['purchase_date'], errors='coerce')
    out['purchase_month'] = date.dt.month
    out['purchase_quarter'] = date.dt.quarter
    day = date.dt.day
    days_in_month = date.dt.days_in_month
    out['is_month_boundary'] = (day.le(5) | day.ge(days_in_month - 4)).fillna(False).astype(int)
    recency_ratio = out['days_since_previous_purchase'].div(out['prior_mean_gap_days'].replace(0, np.nan))
    recency_ratio = recency_ratio.mask(out['new_customer_flag'].eq(1), -1)
    out['recency_to_mean_gap_ratio'] = recency_ratio.fillna(-1)
    older = (out['purchase_count_365d'] - out['purchase_count_90d']).where(
        (out['purchase_count_365d'] - out['purchase_count_90d']).ge(0)
    )
    out['purchase_rate_recent_vs_older_log_diff'] = (
        np.log1p(out['purchase_count_90d'] / 90) - np.log1p(older / 275)
    )
    denom = out['spend_180d'].mask(out['spend_180d'].eq(0), 1)
    out['spend_recent_share_90d'] = out['spend_90d'].div(denom)
    return out


def make_group_preprocessor(model_features, add_engineered=False, add_flags=False, include_categoricals=False, use_cap=True, use_log=True, scaler_kind='robust'):
    # All preprocessing is fitted within each fold. Customer/date stay available to the temporal imputer only.
    cap_cols = [c for c in CAP_CFG.get('columns', []) if c in [
        'prior_mean_purchase_value', 'spend_365d', 'prior_max_purchase_value', 'prior_total_spend'
    ]]
    steps = []
    if use_cap and cap_cols:
        steps.append(('percentile_cap', PercentileCapper(columns=cap_cols, quantile=CAP_CFG.get('quantile', .99))))
    steps.append(('temporal_imputer', ImputadorTemporalAvancado(
        dicionario_estrategias=GROUP_STRATEGIES,
        coluna_cliente=PREP.get('customer_column', 'customer_id'),
        coluna_data='purchase_date',
        new_customer_flag_column=CONDITIONAL.get('new_customer_flag_column', 'new_customer_flag'),
        zero_columns_when_new_customer=CONDITIONAL.get('zero_when_new_customer', []),
        values_when_new_customer=CONDITIONAL.get('values_when_new_customer', {}),
    )))
    if add_engineered:
        steps.append(('group_feature_engineering', FunctionTransformer(add_group_engineered, validate=False)))
    # Apply log only to available columns; the group transform is stateless.
    log_cols = [c for c in LOG_COLUMNS if c in model_features or c in ['prior_total_spend']]
    if use_log:
        steps.append(('group_log_transform', LogTransformer(columns=log_cols)))
    num_features = list(model_features)
    if add_engineered:
        num_features += [c for c in GROUP_ENGINEERED if c not in num_features]
    if add_flags:
        num_features += [c for c in GROUP_FLAGS if c not in num_features]
    scaler = RobustScaler() if scaler_kind == 'robust' else StandardScaler()
    transformers = [('numeric', scaler, num_features)]
    if include_categoricals:
        cat_cols = [c for c in ['payment_type','salesperson','commercial_zone','transport_method','warehouse','document_series'] if c in GROUP_CONFIG['preprocessing']['categorical_features']]
        # Do not use the group's target encoder for regression; use one-hot to avoid target leakage.
        if cat_cols:
            transformers.append(('categorical', Pipeline([
                ('impute', SimpleImputer(strategy='most_frequent')),
                ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=True)),
            ]), cat_cols))
    steps.append(('select_scale_encode', ColumnTransformer(transformers, remainder='drop')))
    return Pipeline(steps)


# Need FunctionTransformer import after definitions for readable pipeline construction.
from sklearn.preprocessing import FunctionTransformer


def build_features(rows, model_features):
    X = group_clean_and_flags(rows)
    # Model feature columns must be present after cleaning; helper columns stay in X for imputation.
    missing = [c for c in model_features if c not in X.columns]
    if missing: raise KeyError(f'Missing model features: {missing}')
    return X


def score(actual, pred, train_y):
    high_cut = train_y.quantile(.90)
    high = actual.gt(high_cut)
    err = pred - actual
    return {
        'MAE': mean_absolute_error(actual, pred),
        'RMSE': mean_squared_error(actual, pred) ** .5,
        'R2': r2_score(actual, pred),
        'High_MAE': mean_absolute_error(actual[high], pred[high]) if high.any() else np.nan,
        'High_signed_error': err[high].mean() if high.any() else np.nan,
        'N_high': int(high.sum()),
    }


# Exact group-imputation-only reference from notebook 06, retained to separate
# the effect of imputation from the additional group preprocessing steps.
IMPUTATION_ONLY_STRATEGIES = {
    "days_since_previous_purchase": "expanding_median",
    "prior_mean_gap_days": "expanding_median",
    "prior_mean_purchase_value": "expanding_median",
    "prior_max_purchase_value": "expanding_median",
    "prior_min_purchase_value": "expanding_median",
    "prior_std_gap_days": -1,
    "prior_std_purchase_value": -1,
    "spend_90d": "zero",
    "purchase_count_90d": "zero",
    "invoice_count_current_purchase": "zero",
    "spend_365d": "median_excess_over_spend_180d",
}
IMPUTATION_ONLY_ZERO_NEW = ["prior_mean_purchase_value", "prior_min_purchase_value", "prior_max_purchase_value", "spend_365d"]
IMPUTATION_ONLY_VALUES_NEW = {"days_since_previous_purchase": -1, "prior_mean_gap_days": -1}

def group_imputation_only_predict(train_rows, valid_rows, model_features, alpha=100.0):
    hist_cols=HISTORY_COLS
    context_cols=["customer_id","purchase_date",*hist_cols,"invoice_count_current_purchase"]
    raw_cols=list(dict.fromkeys([*model_features,"prior_total_spend",*context_cols]))
    def prep(rows):
        ordered=rows.sort_values('purchase_date',kind='stable').reset_index(drop=True)
        X=ordered[raw_cols].copy()
        X=mask_billion_euro_values(X)
        annual=X['spend_365d']; invalid=annual.lt(0)|annual.lt(X['spend_180d']-.01)|annual.gt(X['prior_total_spend']+.01)
        X=X.drop(columns='prior_total_spend').assign(spend_365d=annual.mask(invalid))
        X=clean_spend_inputs(X)
        hist=X[hist_cols].copy()
        for col in DIAG.get('abs_columns',[]):
            if col in hist: hist[col]=pd.to_numeric(hist[col],errors='coerce').abs()
        for col,bounds in DIAG.get('validity_rules',{}).items():
            if col in hist:
                vals=pd.to_numeric(hist[col],errors='coerce'); bad=pd.Series(False,index=hist.index)
                if 'min' in bounds: bad |= vals.lt(bounds['min'])
                if 'max' in bounds: bad |= vals.gt(bounds['max'])
                hist.loc[bad,col]=np.nan
        X[hist_cols]=hist
        X['new_customer_flag']=hist.isna().all(axis=1).astype(int)
        return X,ordered[SPEND_TARGET].reset_index(drop=True)
    Xtr,ytr=prep(train_rows); Xva,yva=prep(valid_rows)
    imputer=ImputadorTemporalAvancado(
        dicionario_estrategias=IMPUTATION_ONLY_STRATEGIES,
        coluna_cliente='customer_id',coluna_data='purchase_date',
        new_customer_flag_column='new_customer_flag',
        zero_columns_when_new_customer=IMPUTATION_ONLY_ZERO_NEW,
        values_when_new_customer=IMPUTATION_ONLY_VALUES_NEW)
    Xtr_i=imputer.fit_transform(Xtr); Xva_i=imputer.transform(Xva)
    scaler=StandardScaler()
    Ztr=scaler.fit_transform(Xtr_i[model_features]); Zva=scaler.transform(Xva_i[model_features])
    model=Ridge(alpha=alpha).fit(Ztr,ytr)
    pred=pd.Series(model.predict(Zva).clip(0,None),index=valid_rows.index)
    return pred

_TRANSFORM_CACHE = {}
def get_group_arrays(year, train_rows, valid_rows, model_features, add_engineered=False, add_flags=False, include_categoricals=False, use_cap=True, use_log=True, scaler_kind='robust'):
    key=(year, tuple(model_features), add_engineered, add_flags, include_categoricals, use_cap, use_log, scaler_kind)
    if key not in _TRANSFORM_CACHE:
        Xtr=build_features(train_rows, model_features)
        Xva=build_features(valid_rows, model_features)
        prep=make_group_preprocessor(model_features, add_engineered, add_flags, include_categoricals, use_cap, use_log, scaler_kind)
        Xt=prep.fit_transform(Xtr)
        Xv=prep.transform(Xva)
        _TRANSFORM_CACHE[key]=(Xt,Xv,prep)
    return _TRANSFORM_CACHE[key]

def fit_predict_group(year, train_rows, valid_rows, model_features, estimator, add_engineered=False, add_flags=False, include_categoricals=False, use_cap=True, use_log=True, scaler_kind='robust'):
    Xt,Xv,prep=get_group_arrays(year,train_rows,valid_rows,model_features,add_engineered,add_flags,include_categoricals,use_cap,use_log,scaler_kind)
    model=clone(estimator).fit(Xt,train_rows[SPEND_TARGET])
    pred=pd.Series(model.predict(Xv).clip(0,None),index=valid_rows.index)
    return model,pred


def main():
    print('Loading data and building chronological folds...', flush=True)
    project_config_path = PROJECT_ROOT / 'config.yaml'
    if project_config_path.exists():
        with project_config_path.open(encoding='utf-8') as f:
            project_config = yaml.safe_load(f)
        train_path = PROJECT_ROOT / project_config['data']['train_path']
    else:
        train_path = SCRIPT_DIR / 'train.csv'
    data = load_spend_data(train_path)
    data = data.loc[data['repeat_purchase_90d'].eq(1) & data[SPEND_TARGET].notna()].copy()
    data = data.sort_values('purchase_date', kind='stable').reset_index(drop=True)
    folds, tuning_folds, splits = make_folds(data)
    feature_sets = {
        name: [c for c in cols if c != 'prior_total_spend']
        for name, cols in {
            name: [c for c in ANNUAL_INPUTS if c not in dropped]
            for name, dropped in FEATURE_BLOCKS_TO_DROP.items()
        }.items()
    }
    base10 = feature_sets['Without current basket']
    fold_summary = pd.DataFrame([
        {'year': y, 'n_train': len(tr), 'n_validation': len(va),
         'train_last_date': tr.purchase_date.max(), 'validation_first': va.purchase_date.min(),
         'validation_last': va.purchase_date.max()}
        for y,(tr,va) in folds.items()
    ])
    fold_summary.to_csv(RESULTS_DIR/'fold_summary.csv', index=False)

    print('Experiment 1/5: preprocessing ablation across 2017-2023...', flush=True)
    rows=[]
    for year,(tr,va) in folds.items():
        marin_inputs=[c for c in ANNUAL_INPUTS if c not in FEATURE_BLOCKS_TO_DROP['Without current basket']]
        marin_pred=marin_fit_predict(tr,va,marin_inputs,100.0)
        rows.append({'year':year,'method':'Marin original','features':'10 selected','alpha':100,**score(va[SPEND_TARGET],marin_pred,tr[SPEND_TARGET])})
        p=group_imputation_only_predict(tr,va,base10,100.0)
        rows.append({'year':year,'method':'Group imputation only (notebook 06)','features':'10 selected','alpha':100,**score(va[SPEND_TARGET].reset_index(drop=True),p.reset_index(drop=True),tr[SPEND_TARGET])})
        for label,cap,log,scale,eng,flags in [
            ('Group imputer + cap + StandardScaler',True,False,'standard',False,False),
            ('Group full config: cap + log + RobustScaler',True,True,'robust',False,False),
            ('Group + engineered features + flags (no log)',True,False,'standard',True,True),
        ]:
            _,pred=fit_predict_group(year,tr,va,base10,Ridge(alpha=100.0),eng,flags,False,cap,log,scale)
            rows.append({'year':year,'method':label,'features':'10 selected','alpha':100,**score(va[SPEND_TARGET],pred,tr[SPEND_TARGET])})
    preprocessing_comparison=pd.DataFrame(rows)
    preprocessing_comparison.to_csv(RESULTS_DIR/'preprocessing_comparison_by_year.csv',index=False)

    print('Experiment 2/5: expanding-fold alpha tuning for group imputation...', flush=True)
    imp_rows=[]
    for alpha in [0.1,1.0,10.0,100.0,1000.0]:
        vals=[]
        for year in range(2017,2023):
            tr,va=folds[year]
            pred=group_imputation_only_predict(tr,va,base10,alpha)
            vals.append(score(va[SPEND_TARGET].reset_index(drop=True),pred.reset_index(drop=True),tr[SPEND_TARGET]))
        imp_rows.append({'alpha':alpha,'mean_MAE_2017_22':np.mean([x['MAE'] for x in vals]),
            'mean_RMSE_2017_22':np.mean([x['RMSE'] for x in vals]),'mean_R2_2017_22':np.mean([x['R2'] for x in vals]),
            **{f'MAE_{year}':vals[year-2017]['MAE'] for year in range(2017,2023)}})
    imputation_expanded=pd.DataFrame(imp_rows).sort_values('mean_MAE_2017_22')
    imputation_expanded.to_csv(RESULTS_DIR/'group_imputation_only_alpha_tuning_2017_22.csv',index=False)
    imp_alpha=float(imputation_expanded.iloc[0]['alpha'])
    tr23,va23=folds[2023]
    imp_pred_2023=group_imputation_only_predict(tr23,va23,base10,imp_alpha)
    imp_2023_score=score(va23[SPEND_TARGET].reset_index(drop=True),imp_pred_2023.reset_index(drop=True),tr23[SPEND_TARGET])
    pd.DataFrame([{'alpha':imp_alpha,**imp_2023_score}]).to_csv(RESULTS_DIR/'group_imputation_only_tuned_2017_22_2023.csv',index=False)

    print('Experiment 3/5: feature-set and alpha tuning on expanding 2017-2022 folds...', flush=True)
    feature_rows=[]
    for fname,features in feature_sets.items():
        for alpha in [0.1,1.0,10.0,100.0,1000.0]:
            vals=[]
            for year in range(2017,2023):
                tr,va=folds[year]
                _,pred=fit_predict_group(year,tr,va,features,Ridge(alpha=alpha),False,False,False,True,False,'standard')
                vals.append(score(va[SPEND_TARGET],pred,tr[SPEND_TARGET]))
            feature_rows.append({'feature_set':fname,'n_features':len(features),'alpha':alpha,
                'mean_MAE_2017_22':np.mean([x['MAE'] for x in vals]),
                'mean_RMSE_2017_22':np.mean([x['RMSE'] for x in vals]),
                'mean_R2_2017_22':np.mean([x['R2'] for x in vals])})
    feature_tuning=pd.DataFrame(feature_rows).sort_values('mean_MAE_2017_22')
    feature_tuning.to_csv(RESULTS_DIR/'group_feature_alpha_tuning_2017_22.csv',index=False)
    best=feature_tuning.iloc[0]
    selected_features=feature_sets[best['feature_set']]
    selected_alpha=float(best['alpha'])
    _,group_cap_pred_2023=fit_predict_group(2023,tr23,va23,selected_features,Ridge(alpha=selected_alpha),False,False,False,True,False,'standard')
    group_cap_score_2023=score(va23[SPEND_TARGET],group_cap_pred_2023,tr23[SPEND_TARGET])
    pd.DataFrame([{'feature_set':best['feature_set'],'alpha':selected_alpha,**group_cap_score_2023}]).to_csv(RESULTS_DIR/'group_feature_alpha_tuned_2017_22_2023.csv',index=False)

    print('Experiment 4/5: compare model families on expanding folds and 2023...', flush=True)
    models={
      'Ridge':Ridge(alpha=selected_alpha),
      'Decision Tree':DecisionTreeRegressor(max_depth=4,min_samples_leaf=25,random_state=42),
      'Random Forest':RandomForestRegressor(n_estimators=100,max_features=.8,min_samples_leaf=10,random_state=42,n_jobs=1),
      'Gradient Boosting':GradientBoostingRegressor(n_estimators=200,learning_rate=.05,max_depth=2,min_samples_leaf=10,random_state=42),
    }
    model_rows=[]
    for name,est in models.items():
        vals=[]
        for year in range(2017,2023):
            tr,va=folds[year]
            _,pred=fit_predict_group(year,tr,va,selected_features,est,False,False,False,True,False,'standard')
            vals.append(score(va[SPEND_TARGET],pred,tr[SPEND_TARGET]))
        _,pred23=fit_predict_group(2023,tr23,va23,selected_features,est,False,False,False,True,False,'standard')
        s23=score(va23[SPEND_TARGET],pred23,tr23[SPEND_TARGET])
        model_rows.append({'model':name,'mean_MAE_2017_22':np.mean([x['MAE'] for x in vals]),
            'mean_RMSE_2017_22':np.mean([x['RMSE'] for x in vals]),'mean_R2_2017_22':np.mean([x['R2'] for x in vals]),
            'MAE_2023':s23['MAE'],'RMSE_2023':s23['RMSE'],'R2_2023':s23['R2']})
    model_comparison=pd.DataFrame(model_rows).sort_values('mean_MAE_2017_22')
    model_comparison.to_csv(RESULTS_DIR/'group_models_expanding_2017_22.csv',index=False)

    print('Finalising 2023 candidate comparison and expanding-year profile...', flush=True)

    marin_inputs=[c for c in ANNUAL_INPUTS if c not in FEATURE_BLOCKS_TO_DROP['Without current basket']]
    marin_pred=marin_fit_predict(tr23,va23,marin_inputs,100.0)
    imp100=group_imputation_only_predict(tr23,va23,base10,100.0)
    _,cap100=fit_predict_group(2023,tr23,va23,base10,Ridge(alpha=100.0),False,False,False,True,False,'standard')
    _,eng100=fit_predict_group(2023,tr23,va23,base10,Ridge(alpha=100.0),True,True,False,True,False,'standard')
    candidate_rows=[
      {'model':'Marin baseline Ridge alpha=100',**score(va23[SPEND_TARGET],marin_pred,tr23[SPEND_TARGET])},
      {'model':'Group imputation only Ridge alpha=100',**score(va23[SPEND_TARGET].reset_index(drop=True),imp100.reset_index(drop=True),tr23[SPEND_TARGET])},
      {'model':'Group imputation + cap + StandardScaler Ridge alpha=100',**score(va23[SPEND_TARGET],cap100,tr23[SPEND_TARGET])},
      {'model':'Group + engineered features + flags (no log) Ridge alpha=100',**score(va23[SPEND_TARGET],eng100,tr23[SPEND_TARGET])},
      {'model':f"Expanded-tuned group Ridge {best['feature_set']} alpha={selected_alpha}",**group_cap_score_2023},
      {'model':f"Group imputation-only Ridge alpha={imp_alpha} tuned 2017-22",**imp_2023_score},
    ]
    candidate_2023=pd.DataFrame(candidate_rows)
    candidate_2023.to_csv(RESULTS_DIR/'selected_candidate_2023.csv',index=False)

    # Expanding yearly score profile for the selected group cap + StandardScaler Ridge.
    expanding=[]
    for year,(tr,va) in folds.items():
        _,pred=fit_predict_group(year,tr,va,selected_features,Ridge(alpha=selected_alpha),False,False,False,True,False,'standard')
        expanding.append({'year':year,'candidate':f"Group Ridge {best['feature_set']} alpha={selected_alpha}",**score(va[SPEND_TARGET],pred,tr[SPEND_TARGET])})
    pd.DataFrame(expanding).to_csv(RESULTS_DIR/'selected_candidate_expanding_years.csv',index=False)

    metadata={
      'eligible_regression_rows':len(data),
      'final_holdout_rows_not_evaluated':len(splits['Final holdout']),
      'selected_feature_set_by_2017_22_expanding_tuning':str(best['feature_set']),
      'selected_alpha_by_2017_22_expanding_tuning':selected_alpha,
      'selected_model_by_2017_22_expanding_comparison':str(model_comparison.iloc[0]['model']),
      'group_imputation_only_alpha_by_2017_22_expanding_tuning':imp_alpha,
      'warning':'2024-2025 final holdout was not evaluated or used for selection. Group target encoding was intentionally excluded from regression; categorical one-hot was tested separately.',
    }
    (RESULTS_DIR/'experiment_metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print('\\nFOLD SUMMARY\\n',fold_summary.to_string(index=False))
    print('\\nPREPROCESSING COMPARISON\\n',preprocessing_comparison.groupby('method')[['MAE','RMSE','R2','High_MAE','High_signed_error']].mean().sort_values('MAE').round(2).to_string())
    print('\\nGROUP IMPUTATION ALPHA TUNING 2017-22\\n',imputation_expanded.round(2).to_string(index=False))
    print('\\nGROUP FEATURE/ALPHA TUNING 2017-22\\n',feature_tuning.round(2).to_string(index=False))
    print('\\nMODEL COMPARISON 2017-22 + 2023\\n',model_comparison.round(2).to_string(index=False))
    print('\\n2023 CANDIDATES\\n',candidate_2023.round(2).to_string(index=False))
    print('\\nMETADATA\\n',metadata)

if __name__=='__main__':
    main()
