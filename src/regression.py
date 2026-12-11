"""Fit and evaluate the 90-day conditional spend models on chronological windows."""

import argparse
from pathlib import Path

import pandas as pd
import yaml
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src.regression_preprocessing import (
    clean_spend_inputs,
    mask_billion_euro_values,
    mask_inconsistent_annual_spend,
)


SPEND_TARGET = "spend_next_90d"
LABEL_WINDOW = pd.Timedelta(days=90)
TUNING_YEARS = (2021, 2022)
VALIDATION_START = pd.Timestamp("2023-01-01")
HOLDOUT_START = pd.Timestamp("2024-01-01")
RIDGE_ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)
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
TREE_GRIDS = {
    "Decision Tree": {"max_depth": [3, 6], "min_samples_leaf": [10, 40]},
    "Random Forest": {"max_features": [0.5, 1.0], "min_samples_leaf": [5, 20]},
    "Gradient Boosting": {"max_depth": [1, 3], "loss": ["squared_error", "huber"]},
}
METRIC_ROUNDING = {
    "MAE (EUR)": 2,
    "RMSE (EUR)": 2,
    "R²": 3,
    "High-band mean signed error (EUR)": 2,
    "High-band MAE (EUR)": 2,
}


def load_spend_data(train_path):
    train = pd.read_csv(train_path)
    train["purchase_date"] = pd.to_datetime(
        train["purchase_date"], format="%Y-%m-%d", errors="coerce"
    )
    return train


def spend_splits(train):
    """Include actual returners with observed spend and purge the 90-day label gaps."""
    data = train.loc[train["repeat_purchase_90d"].eq(1) & train[SPEND_TARGET].notna()]
    dates = data["purchase_date"]
    validation_cutoff = VALIDATION_START - LABEL_WINDOW
    holdout_cutoff = HOLDOUT_START - LABEL_WINDOW
    return {
        "Development training": data.loc[dates.lt(validation_cutoff)],
        "Gap before validation": data.loc[dates.between(
            validation_cutoff, VALIDATION_START, inclusive="left"
        )],
        "Development validation": data.loc[dates.between(
            VALIDATION_START, holdout_cutoff, inclusive="left"
        )],
        "Gap before final holdout": data.loc[dates.between(
            holdout_cutoff, HOLDOUT_START, inclusive="left"
        )],
        "Final holdout": data.loc[dates.ge(HOLDOUT_START)],
        "Unusable purchase date": data.loc[dates.isna()],
    }


def spend_tuning_folds(training_rows):
    folds = {}
    dates = training_rows["purchase_date"]
    for year in TUNING_YEARS:
        start = pd.Timestamp(year, 1, 1)
        end = pd.Timestamp(year + 1, 1, 1) - LABEL_WINDOW
        folds[year] = (
            training_rows.loc[dates.lt(start - LABEL_WINDOW)],
            training_rows.loc[dates.between(start, end, inclusive="left")],
        )
    return folds


def make_spend_pipeline(*model_steps):
    return make_pipeline(
        FunctionTransformer(clean_spend_inputs),
        SimpleImputer(strategy="median", add_indicator=True),
        *model_steps,
    )


def make_spend_models(random_state):
    return {
        "Ridge": make_spend_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "Decision Tree": make_spend_pipeline(
            DecisionTreeRegressor(max_depth=4, min_samples_leaf=25, random_state=random_state)
        ),
        "Random Forest": make_spend_pipeline(
            RandomForestRegressor(
                n_estimators=300, max_features=0.8, min_samples_leaf=10, random_state=random_state
            )
        ),
        "Gradient Boosting": make_spend_pipeline(
            GradientBoostingRegressor(
                n_estimators=200, learning_rate=0.05, max_depth=2,
                min_samples_leaf=10, random_state=random_state,
            )
        ),
    }


def make_annual_spend_pipeline(regression_pipeline, **model_params):
    regression = clone(regression_pipeline)
    regression[-1].set_params(**model_params)
    return make_pipeline(
        FunctionTransformer(mask_billion_euro_values),
        FunctionTransformer(mask_inconsistent_annual_spend),
        regression,
    )


def fit_annual_ridge(training_rows, inputs, alpha):
    ridge = make_spend_pipeline(StandardScaler(), Ridge(alpha=alpha))
    pipeline = make_annual_spend_pipeline(ridge)
    return pipeline.fit(training_rows[inputs], training_rows[SPEND_TARGET])


def predict_spend(pipeline, features):
    return pd.Series(pipeline.predict(features).clip(0, None), index=features.index)


def spend_metrics(actual_spend, predictions):
    errors = predictions - actual_spend
    squared_errors = errors.pow(2)
    total_variation = (actual_spend - actual_spend.mean()).pow(2).sum()
    return {
        "MAE (EUR)": errors.abs().mean(),
        "RMSE (EUR)": squared_errors.mean() ** 0.5,
        "R²": 1 - squared_errors.sum() / total_variation if total_variation > 0 else float("nan"),
    }


def spend_metrics_with_high_band(actual_spend, predictions, high_cutoff):
    high_errors = (predictions - actual_spend).loc[actual_spend.gt(high_cutoff)]
    return {
        **spend_metrics(actual_spend, predictions),
        "High-band mean signed error (EUR)": high_errors.mean(),
    }


def spend_bands(actual_spend, reference_spend):
    median = reference_spend.median()
    upper_cutoff = reference_spend.quantile(0.90)
    return pd.cut(
        actual_spend,
        bins=[-float("inf"), median, upper_cutoff, float("inf")],
        labels=[
            f"Up to {median:,.2f}",
            f"Over {median:,.2f} to {upper_cutoff:,.2f}",
            f"Over {upper_cutoff:,.2f}",
        ],
    ).rename("Actual spend band (EUR)")


def spend_band_results(actual_spend, predictions, bands):
    signed_error = predictions - actual_spend
    errors = pd.DataFrame(
        {"absolute_error": signed_error.abs(), "signed_error": signed_error}
    )
    return errors.groupby(bands, observed=True).agg(
        Purchases=("signed_error", "size"),
        **{
            "MAE (EUR)": ("absolute_error", "mean"),
            "Mean signed error (EUR)": ("signed_error", "mean"),
        },
    ).round(2)


def annual_feature_sets():
    return {
        name: [column for column in ANNUAL_INPUTS if column not in dropped]
        for name, dropped in FEATURE_BLOCKS_TO_DROP.items()
    }


def tune_annual_models(models, feature_sets, folds):
    """Rank feature sets and hyperparameters by equal-weight mean tuning-year MAE."""
    rows = []
    for name, model in models.items():
        if name == "Ridge":
            settings = [{"alpha": alpha} for alpha in RIDGE_ALPHAS]
        else:
            settings = [{}, *ParameterGrid(TREE_GRIDS[name])]
        for feature_set, inputs in feature_sets.items():
            for candidate_order, params in enumerate(settings):
                candidate_scores = {}
                for year, (train, validation) in folds.items():
                    pipeline = make_annual_spend_pipeline(model, **params)
                    pipeline.fit(train[inputs], train[SPEND_TARGET])
                    predictions = predict_spend(pipeline, validation[inputs])
                    candidate_scores[year] = (predictions - validation[SPEND_TARGET]).abs().mean()
                rows.append({
                    "Model": name,
                    "Feature set": feature_set,
                    "Base predictors": len(inputs) - 1,  # Lifetime spend checks annual spend.
                    "Parameter overrides": params,
                    "Candidate order": candidate_order,
                    **candidate_scores,
                    "Mean MAE (EUR)": sum(candidate_scores.values()) / len(candidate_scores),
                })
    return pd.DataFrame(rows).sort_values(
        ["Mean MAE (EUR)", "Base predictors", "Candidate order"], kind="stable"
    )


def compare_tuned_models(models, feature_sets, selected_settings, train, validation):
    """Refit each selected candidate and compare it on the same later window."""
    actual = validation[SPEND_TARGET]
    high_cutoff = train[SPEND_TARGET].quantile(0.90)
    high_band = actual.gt(high_cutoff)
    rows = {}
    for name, settings in selected_settings.iterrows():
        inputs = feature_sets[settings["Feature set"]]
        pipeline = make_annual_spend_pipeline(models[name], **settings["Parameter overrides"])
        pipeline.fit(train[inputs], train[SPEND_TARGET])
        predictions = predict_spend(pipeline, validation[inputs])
        rows[name] = {
            "Tuning mean MAE (EUR)": settings["Mean MAE (EUR)"],
            **spend_metrics_with_high_band(actual, predictions, high_cutoff),
            "High-band MAE (EUR)": (predictions - actual).loc[high_band].abs().mean(),
        }
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("Model").sort_values("MAE (EUR)")


def compare_current_basket(train, validation):
    """Compare the same two feature sets at both alpha values on the same purchases."""
    feature_sets = annual_feature_sets()
    actual = validation[SPEND_TARGET]
    high_cutoff = train[SPEND_TARGET].quantile(0.90)
    rows = []
    for alpha in (1.0, 100.0):
        for feature_set in ("All predictors", "Without current basket"):
            inputs = feature_sets[feature_set]
            model = fit_annual_ridge(train, inputs, alpha)
            predictions = predict_spend(model, validation[inputs])
            rows.append({
                "Alpha": alpha,
                "Feature set": feature_set,
                **spend_metrics_with_high_band(actual, predictions, high_cutoff),
            })
    comparison = pd.DataFrame(rows).set_index(["Alpha", "Feature set"])
    mae = comparison["MAE (EUR)"]
    comparison["MAE change vs all predictors (EUR)"] = mae.sub(
        mae.xs("All predictors", level="Feature set"), level="Alpha"
    )
    return comparison


def holdout_by_history(returners, predictions):
    """Show label coverage on all actual returners and errors where labels exist."""
    bands = pd.cut(
        returners["prior_purchase_count"],
        bins=[-float("inf"), 2, 9, float("inf")],
        labels=["0–2", "3–9", "10+"],
    ).cat.add_categories(["Unknown"]).fillna("Unknown")
    signed_errors = predictions.reindex(returners.index) - returners[SPEND_TARGET]
    totals = returners.assign(signed_error=signed_errors, absolute_error=signed_errors.abs())
    report = totals.groupby(bands, observed=True).agg(
        Returners=(SPEND_TARGET, "size"),
        Recorded=(SPEND_TARGET, "count"),
        **{
            "MAE (EUR)": ("absolute_error", "mean"),
            "Mean signed error (EUR)": ("signed_error", "mean"),
        },
    ).rename_axis("Prior purchases")
    report.insert(2, "Coverage (%)", 100 * report["Recorded"] / report["Returners"])
    return report


def evaluate_holdout(training_rows, holdout, selected_inputs, selected_alpha):
    model = fit_annual_ridge(training_rows, selected_inputs, selected_alpha)
    actual = holdout[SPEND_TARGET]
    baseline = pd.Series(training_rows[SPEND_TARGET].median(), index=actual.index)
    predictions = predict_spend(model, holdout[selected_inputs])
    scores = pd.DataFrame.from_dict(
        {"Training median": spend_metrics(actual, baseline),
         "Selected Ridge": spend_metrics(actual, predictions)},
        orient="index",
    ).rename_axis("Model")
    return model, predictions, scores


def main():
    from src.explainability import explain_spend_ridge

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    args = parser.parse_args()
    with args.config.open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    train = load_spend_data(args.config.parent / config["data"]["train_path"])
    splits = spend_splits(train)
    development_train = splits["Development training"]
    validation = splits["Development validation"]
    holdout = splits["Final holdout"]
    pre_holdout = train.loc[
        train["repeat_purchase_90d"].eq(1)
        & train[SPEND_TARGET].notna()
        & train["purchase_date"].lt(HOLDOUT_START - LABEL_WINDOW)
    ]
    feature_sets = annual_feature_sets()
    models = make_spend_models(config["preprocessing"]["random_state"])
    tuned = tune_annual_models(models, feature_sets, spend_tuning_folds(development_train))
    settings = tuned.drop_duplicates("Model").set_index("Model")
    print("Selected settings from 2021–22")
    print(settings[["Feature set", "Parameter overrides", *TUNING_YEARS]].round(2).to_string())
    print("\nModel comparison on the 2023 development window")
    print(compare_tuned_models(
        models, feature_sets, settings, development_train, validation
    ).round(METRIC_ROUNDING | {"Tuning mean MAE (EUR)": 2}).to_string())
    print("\nRidge comparison with and without current-basket features")
    print(compare_current_basket(development_train, validation).round(
        METRIC_ROUNDING | {"MAE change vs all predictors (EUR)": 2}
    ).to_string())

    ridge_settings = settings.loc["Ridge"]
    inputs = feature_sets[ridge_settings["Feature set"]]
    model, predictions, scores = evaluate_holdout(
        pre_holdout, holdout, inputs, ridge_settings["Parameter overrides"]["alpha"]
    )
    returners = train.loc[
        train["repeat_purchase_90d"].eq(1) & train["purchase_date"].ge(HOLDOUT_START)
    ]
    print(f"\nFinal holdout: {len(holdout)} of {len(returners)} returners had recorded spend")
    print(scores.round(METRIC_ROUNDING).to_string())
    actual = holdout[SPEND_TARGET]
    reference = pre_holdout[SPEND_TARGET]
    print("\nRidge errors by actual spend band")
    print(spend_band_results(actual, predictions, spend_bands(actual, reference)).to_string())
    print("\nHoldout spend-label coverage and errors by purchase history")
    print(holdout_by_history(returners, predictions).round(2).to_string())

    contributions, case_summary = explain_spend_ridge(
        model, holdout[inputs], actual, reference.quantile(0.90)
    )
    print("\nGlobal Ridge feature contributions on the holdout")
    print(contributions.abs().mean().sort_values(ascending=False).round(2).to_string())
    print("\nLargest underestimate among high-spend holdout purchases")
    if not case_summary.empty:
        row = case_summary.name
        print(f"Purchase ID: {holdout.at[row, 'ID']}")
        print(case_summary.round(2).to_string())
        print(contributions.loc[row].sort_values(key=lambda values: values.abs(), ascending=False)
              .round(2).to_string())
    else:
        print("No high-spend purchase was underestimated.")


if __name__ == "__main__":
    main()
