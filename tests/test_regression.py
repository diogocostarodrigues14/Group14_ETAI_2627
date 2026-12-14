from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.linear_model import Ridge

from src import regression
from src.preprocessing import build_preprocessor2, prepare_purchases
from src.regression import (
    ConditionalSpendRegressor,
    ReturnerOnlyYearlySplit,
    SpendVoteSelector,
    build_regression_pipeline,
    feature_report,
    prepare_prediction_data,
    prepare_training_data,
    predict_returning_customers,
    predict_single_purchase,
)
from src.regression_preprocessing import (
    AnnualSpendCoherenceClipper,
    RegressionInputCleaner,
    SameDayTemporalImputer,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def config():
    return regression.load_regression_config(ROOT / "config_regression.yaml")


@pytest.fixture(scope="module")
def raw():
    return pd.read_csv(ROOT / "data/raw/train.csv")


def test_same_clean_purchases_and_numeric_transforms_as_classification(raw, config):
    shared = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    X_class, y_class, base, n_removed = prepare_purchases(raw, shared, training=True)
    X, y, frame = prepare_training_data(raw, config)
    assert n_removed == 65
    assert len(X) == 6469
    assert int(y.notna().sum()) == 3425
    pd.testing.assert_frame_equal(frame, base)
    pd.testing.assert_frame_equal(X, X_class)
    assert not {"ID", "random_noise", "repeat_purchase_90d", "spend_next_90d"} & set(X)
    assert y.equals(frame["spend_next_90d"].where(y_class.eq(1)))

    numeric = shared["preprocessing"]["numeric_features"]
    expected = [name for name in numeric if name != "customer_repurchase_rate_90d"]
    positions_numeric = [numeric.index(name) for name in expected]
    assert len(expected) == 29
    classifier = build_preprocessor2(shared["preprocessing"])
    pipeline = build_regression_pipeline(config)
    prep = pipeline.named_steps["prep"]
    class_train = classifier.fit_transform(X_class, y_class)
    spend_train = prep.fit_transform(X, y)
    assert "taxa_recompra" not in prep.named_steps
    assert "taxa_recompra" in classifier.named_steps
    assert list(prep["transformacoes"].get_feature_names_out()) == expected
    np.testing.assert_array_equal(spend_train, class_train[:, positions_numeric])
    assert np.isfinite(spend_train).all()

    test = pd.read_csv(ROOT / config["data"]["test_path"]).sample(100, random_state=8)
    X_test, test_frame = prepare_prediction_data(test, config)
    assert test_frame["ID"].tolist() == test["ID"].tolist()
    X_class_test, _, class_frame, _ = prepare_purchases(test, shared, training=False)
    positions = pd.Index(class_frame.ID).get_indexer(test_frame.ID)
    class_rows = classifier.transform(X_class_test)[positions][:, positions_numeric]
    np.testing.assert_array_equal(prep.transform(X_test), class_rows)


def test_mask_invalid_labels_after_shared_cleaning(config, raw):
    sample = raw.dropna(subset=["purchase_date"]).head(5).copy()
    sample["repeat_purchase_90d"] = [0, 1, 1, 1, 1]
    sample["spend_next_90d"] = [300, np.inf, -1, np.nan, 0]
    _, y, _ = prepare_training_data(sample, config)
    assert y.dropna().tolist() == [0]


def test_ridge_selection_uses_labelled_spend_only(raw, config):
    X, y, _ = prepare_training_data(raw, config)
    pipeline = build_regression_pipeline(config).fit(X.iloc[:400], y.iloc[:400])
    model = pipeline.named_steps["model"]
    selector = pipeline.named_steps["select"]
    report = feature_report(pipeline)
    assert isinstance(model.estimator_, Ridge)
    assert len(report) == 29
    assert model.n_training_purchases_ == 400
    assert model.n_labelled_returners_ == selector.n_labelled_returners_ == y.iloc[:400].count()
    assert model.estimator_.n_features_in_ == report.selected.sum()
    np.testing.assert_array_equal(report.selected, report.votes >= 2)
    assert np.isfinite(pipeline.predict(X.iloc[400:420])).all()
    assert "select__min_votes" in regression._search_spaces(config, "ridge")

    config["feature_selection"]["enabled"] = False
    fixed = build_regression_pipeline(config).fit(X.iloc[:400], y.iloc[:400])
    assert "select" not in fixed.named_steps
    assert fixed["model"].estimator_.n_features_in_ == 29
    assert "select__min_votes" not in regression._search_spaces(config, "ridge")


def test_spend_votes_ignore_unlabelled_rows():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(200, 5))
    y = np.where(np.arange(200) % 2, 100 + 10 * X[:, 2], np.nan)
    selector = SpendVoteSelector().fit(X, y)
    X[np.isnan(y)] = 1e6
    other = SpendVoteSelector().fit(X, y)
    np.testing.assert_array_equal(selector.votes_, other.votes_)
    assert selector.get_support()[2]


def test_training_respects_explicit_choice_after_evaluation(config, tmp_path):
    config["project_root"] = tmp_path
    config["regression"]["results_dir"] = "."
    (tmp_path / "regression_model_selection.yaml").write_text(
        "selected_model: ridge\nfeature_set: shared_annual_imputation\n", encoding="utf-8"
    )
    assert regression.model_choice(config) == ("ridge", "group_numeric_29")
    assert regression.model_choice(config, feature_set="all_predictors")[1] == "all_predictors"
    config["regression"]["use_evaluation_selection"] = True
    assert regression.model_choice(config)[1] == "shared_annual_imputation"


def test_yearly_tuning_and_saved_model_with_cutoff(raw, config, tmp_path):
    X, y, _ = prepare_training_data(raw, config)
    early = X.purchase_date.dt.year.le(2019)
    X, y = X[early], y[early]
    scores = regression.validate_pipeline(
        config, build_regression_pipeline(config), X, y, "ridge", tuned=True, trials=1
    )
    assert scores.validation_year.tolist() == [2019]
    assert scores.MAE.gt(0).all()
    assert scores.n_validation_returners.sum() == y[X.purchase_date.dt.year.eq(2019)].count()

    config["project_root"] = tmp_path
    config["data"]["test_path"] = "test.csv"
    pd.DataFrame({"purchase_date": ["2018-01-01"]}).to_csv(tmp_path / "test.csv", index=False)
    config["tuning"]["enabled"] = False
    pipeline, metadata = regression.train_final_model(config, X, y)
    cutoff = pd.Timestamp("2018-01-01") - pd.Timedelta(days=90)
    assert metadata["training_purchase_rows"] == (X.purchase_date < cutoff).sum()
    assert metadata["labelled_returners"] == y[X.purchase_date < cutoff].count()
    assert metadata["best_params"] == {}
    saved = joblib.load(regression.save_model(config, pipeline, metadata))
    assert saved["pipeline"].memory is None
    np.testing.assert_allclose(saved["pipeline"].predict(X.tail()), pipeline.predict(X.tail()))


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

    assert splitter.validation_years(X) == list(range(2019, 2025))
    assert [int(X.iloc[val].purchase_date.dt.year.iloc[0]) for _, val in folds] == splitter.validation_years(X)
    for train_idx, val_idx in folds:
        val_start = pd.Timestamp(X.iloc[val_idx].purchase_date.dt.year.iloc[0], 1, 1)
        assert X.iloc[train_idx].purchase_date.max() < val_start - pd.Timedelta(days=90)
        assert y.iloc[val_idx].notna().all()


def test_conditional_regressor_fits_only_labelled_rows_but_preprocesses_all_rows():
    X = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]})
    y = pd.Series([10.0, np.nan, 30.0, np.nan])
    model = ConditionalSpendRegressor(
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


def test_single_purchase_returns_spend_only_after_positive_classification(config):
    class FixedSpend:
        def predict(self, X):
            assert len(X) == 1
            return np.array([456.78])

    raw = pd.read_csv(ROOT / config["data"]["test_path"]).head(1)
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


def test_model_family_outputs_do_not_overwrite_ridge(config):
    original = config["regression"].copy()
    regression.set_model_output_paths(config, "ridge")
    assert original == config["regression"]
    regression.set_model_output_paths(config, "random_forest")
    settings = config["regression"]
    assert Path(settings["model_path"]).name == "regression_shared_random_forest.joblib"
    assert Path(settings["results_dir"]).name == "random_forest"
    assert Path(settings["output_path"]).parent == Path(settings["results_dir"])
    assert settings["classification_path"] == original["classification_path"]


def test_newer_shared_calendar_and_folds(config, raw):
    shared = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    assert config["yearly_cv"] == shared["yearly_cv"]
    X, y, _ = prepare_training_data(raw, config)
    cv = regression._splitter(config)
    assert cv.validation_years(X) == list(range(2019, 2025))
    assert sum(len(v) for _, v in cv.split(X, y)) == 2271
    assert regression._splitter(config, inner=True).initial_train_years == 2
    names = config["preprocessing"]["numeric_features"]
    assert {"purchase_month", "is_month_boundary"} <= set(names)
    assert not {"purchase_year", "basket_vs_history_log_diff", "customer_repurchase_rate_90d"} & set(names)


def test_default_forest_fit_has_separate_files(config):
    regression.set_model_output_paths(config, "random_forest", no_tuning=True)
    assert not config["tuning"]["enabled"]
    assert Path(config["regression"]["model_path"]).name == "regression_shared_random_forest_default.joblib"
    assert Path(config["regression"]["results_dir"]).name == "random_forest_default"
