import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import FunctionTransformer

from src.regression import (
    ConditionalSpendRegressor,
    ReturnerOnlyYearlySplit,
    prepare_training_data,
    predict_returning_customers,
    predict_single_purchase,
)
from src.regression_preprocessing import (
    AnnualSpendCoherenceClipper,
    RegressionInputCleaner,
    SameDayTemporalImputer,
)


def test_training_data_uses_only_observed_returner_spend():
    import yaml
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "config_regression.yaml").read_text(encoding="utf-8"))
    raw = pd.read_csv(root / config["data"]["train_path"])
    X, y, frame = prepare_training_data(raw, config)

    assert len(X) == 6469  # 65 purchases with invalid/missing dates are excluded.
    assert int(y.notna().sum()) == 3425
    expected_labels = frame["repeat_purchase_90d"].eq(1) & frame["spend_next_90d"].notna()
    assert y.notna().reset_index(drop=True).equals(expected_labels.reset_index(drop=True))
    assert pd.to_datetime(X["purchase_date"]).notna().all()


def test_regression_input_cleaner_masks_incoherent_annual_spend():
    X = pd.DataFrame({
        "days_since_previous_purchase": [10, -1],
        "spend_365d": [80.0, 100.0],
        "spend_180d": [90.0, 40.0],
        "prior_total_spend": [120.0, 120.0],
    })
    cleaned = RegressionInputCleaner().fit_transform(X)
    assert pd.isna(cleaned.loc[0, "spend_365d"])
    assert cleaned.loc[1, "spend_365d"] == 100.0
    assert pd.isna(cleaned.loc[1, "days_since_previous_purchase"])
    assert "prior_total_spend" in cleaned.columns


def test_same_day_temporal_imputation_is_independent_of_row_order():
    X = pd.DataFrame({
        "purchase_date": pd.to_datetime(["2020-01-01", "2020-02-01", "2020-02-01"]),
        "customer_id": [1, 1, 2],
        "gap": [10.0, np.nan, 100.0],
    })
    imputer = SameDayTemporalImputer({"gap": "expanding_median"})
    result = imputer.fit_transform(X)
    shuffled = X.iloc[[0, 2, 1]].reset_index(drop=True)
    shuffled_result = SameDayTemporalImputer({"gap": "expanding_median"}).fit_transform(shuffled)

    original_missing = result.loc[1, "gap"]
    shuffled_missing = shuffled_result.loc[2, "gap"]
    assert original_missing == 10.0
    assert shuffled_missing == original_missing


def test_returner_split_uses_calendar_days_and_excludes_partial_year():
    dates = pd.date_range("2015-01-01", "2025-02-15", freq="MS")
    X = pd.DataFrame({"purchase_date": dates})
    y = pd.Series(np.where(np.arange(len(X)) % 3 == 0, np.nan, 100.0))
    splitter = ReturnerOnlyYearlySplit(initial_train_years=4, gap_days=90)
    folds = list(splitter.split(X, y))

    assert [int(X.iloc[val].purchase_date.dt.year.iloc[0]) for _, val in folds] == list(range(2019, 2025))
    for train_idx, val_idx in folds:
        val_start = pd.Timestamp(X.iloc[val_idx].purchase_date.dt.year.iloc[0], 1, 1)
        assert X.iloc[train_idx].purchase_date.max() < val_start - pd.Timedelta(days=90)
        assert y.iloc[val_idx].notna().all()


def test_conditional_regressor_fits_only_labelled_rows_but_preprocesses_all_rows():
    X = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]})
    y = pd.Series([10.0, np.nan, 30.0, np.nan])
    model = ConditionalSpendRegressor(
        preprocessor=FunctionTransformer(validate=False),
        estimator=Ridge(alpha=1.0),
    ).fit(X, y)

    assert model.n_training_purchases_ == 4
    assert model.n_labelled_returners_ == 2
    assert len(model.predict(X)) == 4
    assert np.isfinite(model.predict(X)).all()


def test_batch_spend_predictions_follow_classifier_ids_and_filter_positive_rows():
    class SimplePredictor:
        def predict(self, X):
            return X["x"].to_numpy(dtype=float) * 10

    X = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    ids = pd.Series([101, 102, 103])
    decisions = pd.DataFrame({
        "ID": [103, 101, 102],
        "repeat_purchase_90d": [1, 0, 1],
    })
    result = predict_returning_customers(
        SimplePredictor(), X, ids, decisions, id_column="ID"
    )

    assert result["ID"].tolist() == [102, 103]
    assert result["spend_next_90d"].tolist() == [20.0, 30.0]
    assert result["repeat_purchase_90d"].eq(1).all()


def test_temporal_imputation_prediction_does_not_depend_on_other_prediction_rows():
    training = pd.DataFrame({
        "purchase_date": pd.to_datetime(["2020-01-01", "2020-02-01", "2020-03-01"]),
        "customer_id": [1, 1, 2],
        "gap": [10.0, 20.0, 30.0],
    })
    fitted = SameDayTemporalImputer({"gap": "expanding_median"}).fit(training)

    first = pd.DataFrame({
        "purchase_date": pd.to_datetime(["2021-01-01"]),
        "customer_id": [1],
        "gap": [np.nan],
    })
    batch = pd.concat([
        first,
        pd.DataFrame({
            "purchase_date": pd.to_datetime(["2021-01-02", "2021-01-03"]),
            "customer_id": [1, 3],
            "gap": [999.0, -999.0],
        }),
    ], ignore_index=True)

    one_row_value = fitted.transform(first).loc[0, "gap"]
    batch_value = fitted.transform(batch).loc[0, "gap"]
    assert one_row_value == batch_value


def test_single_purchase_skips_regression_for_predicted_non_returner():
    class MustNotPredict:
        def predict(self, X):
            raise AssertionError("Regression must not run for a predicted non-returner.")

    raw = pd.DataFrame({"ID": [501]})
    result = predict_single_purchase(MustNotPredict(), raw, {"diagnostics": {"id_column": "ID"}}, 0)

    assert result == {"ID": 501, "repeat_purchase_90d": 0, "spend_next_90d": None}


def test_single_purchase_returns_spend_only_after_positive_classification():
    import yaml
    from pathlib import Path

    class FixedSpend:
        def predict(self, X):
            assert len(X) == 1
            return np.array([456.78])

    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "config_regression.yaml").read_text(encoding="utf-8"))
    raw = pd.read_csv(root / config["data"]["test_path"]).head(1)
    result = predict_single_purchase(FixedSpend(), raw, config, 1)

    assert result["ID"] == raw["ID"].iloc[0]
    assert result["repeat_purchase_90d"] == 1
    assert result["spend_next_90d"] == 456.78


def test_imputed_annual_spend_is_capped_by_prior_lifetime_spend():
    frame = pd.DataFrame({
        "spend_365d": [150.0, 40.0, np.nan],
        "prior_total_spend": [100.0, 80.0, 60.0],
    })
    result = AnnualSpendCoherenceClipper().fit_transform(frame)

    assert result["spend_365d"].tolist()[:2] == [100.0, 40.0]
    assert pd.isna(result.loc[2, "spend_365d"])
