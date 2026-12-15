from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

import main as joint
from regression_main import main, parse_args
from src import regression_workflow as workflow
from src.regression_evaluation import validate_pipeline
from src.regression_workflow import (
    classifier_decisions, digest, fit_and_save, load_parameters, new_run, prediction_frames,
)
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
    pipeline = build_regression_pipeline(config, "ridge").fit(X.iloc[:400], y.iloc[:400])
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
    fixed = build_regression_pipeline(config, "ridge").fit(X.iloc[:400], y.iloc[:400])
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


def test_default_and_explicit_estimator(config):
    default = build_regression_pipeline(config)
    assert not config["tuning"]["enabled"]
    assert not config["shap"]["enabled"]
    assert config["model"]["type"] == "random_forest"
    assert default["model"].estimator.n_estimators == 135
    assert isinstance(default["model"].estimator, RandomForestRegressor)
    assert isinstance(build_regression_pipeline(config, "ridge")["model"].estimator, Ridge)


def test_tuned_parameter_file_reproduces_fit_without_search(config, raw, tmp_path, monkeypatch):
    X, y, _ = prepare_training_data(raw, config)
    early = X.purchase_date.dt.year.le(2017)
    train, labels = X.loc[early], y.loc[early]
    original = fit_and_save(config, train, labels, tmp_path, "ridge", "tuned", trials=1)
    saved = load_parameters(tmp_path / "best_parameters.json")
    assert saved["n_trials"] == 1
    assert saved["best_params"]["model__estimator__alpha"] == original["model"].estimator_.alpha
    assert saved["best_params"]["select__min_votes"] == original["select"].min_votes

    def forbid_search(*args, **kwargs):
        pytest.fail("A saved fit must not call Optuna")

    monkeypatch.setattr(regression, "tune_pipeline", forbid_search)
    restored, metadata = regression.train_final_model(config, train, labels, saved=saved)
    assert metadata["stage"] == "saved" and metadata["n_trials"] == 0
    assert metadata["best_params"] == saved["best_params"]
    assert metadata["selected_features"] == saved["selected_features"]
    np.testing.assert_allclose(restored.predict(X.tail(20)), original.predict(X.tail(20)))


def test_configured_parameters_match_final_optuna_study(config):
    saved = load_parameters(ROOT / "experiments/regression/results/optuna_parameters.json")
    assert saved["n_trials"] == 30
    pipeline = build_regression_pipeline(config)
    assert pipeline["model"].estimator.get_params() == saved["estimator_params"]
    assert pipeline["select"].min_votes == saved["min_votes"] == 2
    assert parse_args(["--params", "best_parameters.json"]).command == "run"


@pytest.mark.parametrize("name", list(regression.REGRESSORS))
def test_switch_model_from_yaml(config, name):
    config["model"]["type"] = name
    estimator = build_regression_pipeline(config)["model"].estimator
    assert isinstance(estimator, regression.REGRESSORS[name])
    for key, value in config["model"]["params"][name].items():
        assert estimator.get_params()[key] == value


def test_inconsistent_saved_settings_are_rejected(config, raw):
    saved = load_parameters(ROOT / "experiments/regression/results/optuna_parameters.json")
    X, y, _ = prepare_training_data(raw, config)
    with pytest.raises(ValueError, match="requested model"):
        regression.train_final_model(config, X, y, "ridge", saved=saved)
    with pytest.raises(ValueError, match="feature set"):
        regression.train_final_model(config, X, y, saved={**saved, "feature_set": "other"})
    saved["estimator_params"]["n_estimators"] = 1
    with pytest.raises(ValueError, match="conflicts"):
        regression.train_final_model(config, X, y, saved=saved)


def test_yearly_tuning_and_saved_model_with_cutoff(raw, config, tmp_path):
    X, y, _ = prepare_training_data(raw, config)
    early = X.purchase_date.dt.year.le(2019)
    X, y = X[early], y[early]
    scores = validate_pipeline(
        config, build_regression_pipeline(config, "ridge"), X, y, "ridge", tuned=True, trials=1
    )
    assert scores.validation_year.tolist() == [2019]
    assert scores.MAE.gt(0).all()
    assert scores.n_validation_returners.sum() == y[X.purchase_date.dt.year.eq(2019)].count()

    config["project_root"] = tmp_path
    config["data"]["test_path"] = "test.csv"
    pd.DataFrame({"purchase_date": ["2018-01-01"]}).to_csv(tmp_path / "test.csv", index=False)
    pipeline, metadata = regression.train_final_model(config, X, y, "ridge")
    cutoff = pd.Timestamp("2018-01-01") - pd.Timedelta(days=90)
    assert metadata["training_purchase_rows"] == (X.purchase_date < cutoff).sum()
    assert metadata["labelled_returners"] == y[X.purchase_date < cutoff].count()
    assert metadata["n_trials"] == 0
    assert metadata["best_params"]["model__estimator__alpha"] == config["model"]["params"]["ridge"]["alpha"]
    saved = regression.save_model(tmp_path / "test.joblib", pipeline, metadata)
    assert saved["pipeline"].memory is None
    np.testing.assert_allclose(saved["pipeline"].predict(X.tail()), pipeline.predict(X.tail()))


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


def test_missing_or_invalid_test_date_blocks_final_fit(config, tmp_path):
    config["project_root"] = tmp_path
    config["data"]["test_path"] = "test.csv"
    X = pd.DataFrame({"purchase_date": pd.to_datetime(["2020-01-01"])})
    y = pd.Series([50])
    with pytest.raises(FileNotFoundError):
        regression.eligible_training_data(config, X, y)
    (tmp_path / "test.csv").write_text("purchase_date\ninvalid\n", encoding="utf-8")
    with pytest.raises(ValueError, match="valid date"):
        regression.eligible_training_data(config, X, y)


@pytest.mark.parametrize("args", [
    ["train", "--trials", "0"],
    ["run", "--trials", "-1"],
    ["train", "--no-tuning", "--trials", "2"],
    ["train", "--params", "saved.json", "--trials", "1"],
    ["run", "--params", "saved.json", "--stage", "tuned"],
    ["evaluate", "--params", "saved.json"],
    ["predict", "--model-name", "ridge"],
    ["release", "--model-name", "ridge"],
])
def test_invalid_cli_combinations(args):
    with pytest.raises(SystemExit):
        parse_args(args)


def test_trials_and_other_models_have_separate_run_directories(config, tmp_path):
    config["project_root"] = tmp_path
    runs = [new_run(config, label) for label in ["ridge_default", "random_forest_tuned", "ridge_default"]]
    assert len(set(runs)) == 3
    for folder in runs:
        assert folder.is_relative_to(tmp_path / "results/regression_runs")
        assert not folder.is_relative_to(tmp_path / config["regression"]["results_dir"])


def test_prediction_cannot_replace_release(config):
    for target in ["models/regression.joblib", "results/regression/predictions.csv"]:
        with pytest.raises(ValueError, match="outside the release"):
            main(["predict", "--config", str(ROOT / "config_regression.yaml"),
                  "--output", str(ROOT / target)])


def test_reject_stale_decisions_even_with_same_ids(config, tmp_path):
    purchases = pd.read_csv(ROOT / config["data"]["test_path"]).head(12)
    decisions, _ = classifier_decisions(config, purchases)
    csv = tmp_path / "decisions.csv"
    decisions.iloc[::-1].to_csv(csv, index=False)
    matched, _ = classifier_decisions(config, purchases, csv)
    pd.testing.assert_frame_equal(decisions, matched)
    decisions.loc[0, "repeat_purchase_90d"] = 1 - decisions.loc[0, "repeat_purchase_90d"]
    decisions.to_csv(csv, index=False)
    with pytest.raises(ValueError, match="disagrees"):
        classifier_decisions(config, purchases, csv)


def test_history_reports_distinguish_search_and_fixed_settings(config):
    history = pd.read_csv(ROOT / "experiments/regression/results/yearly_results.csv")
    assert len(history) == 54 and history.optuna_trials.eq(np.where(history.stage.eq("tuned"), 30, 0)).all()
    forest = history.loc[history.model.eq("random_forest")].groupby("stage").MAE.mean()
    assert forest["default"] == pytest.approx(1357.49569)
    assert forest["tuned"] == pytest.approx(1362.67596)
    folder = ROOT / config["regression"]["results_dir"]
    scores = pd.read_csv(folder / "yearly_results.csv")
    assert set(scores.model) == {"median", config["model"]["type"]}
    assert scores.optuna_trials.eq(0).all()
    runs = pd.read_csv(folder / "runs.csv", dtype={"run": str})
    assert runs["mean"].is_monotonic_increasing
    configured = scores.loc[scores.stage.eq("configured")]
    assert configured.validation_year.tolist() == list(range(2019, 2025))
    assert np.isclose(runs["mean"], configured.MAE.mean()).any()


def test_prediction_frames_with_no_returns_keep_all_ids(config):
    raw = pd.read_csv(ROOT / config["data"]["test_path"]).head(7)
    decisions = raw[["ID"]].iloc[::-1].assign(repeat_purchase_90d=0)
    spend, combined = prediction_frames(config, None, raw, decisions)
    assert spend.empty and list(spend) == ["ID", "spend_next_90d"]
    assert combined.ID.equals(raw.ID) and combined.spend_next_90d.isna().all()


def test_shap_requires_explicit_opt_in(config, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(workflow, "explain_saved_regression_model", lambda *args: calls.append(args))
    workflow.explain_if_enabled(config, "cfg", "fit", tmp_path)
    assert not calls
    config["shap"]["enabled"] = True
    workflow.explain_if_enabled(config, "cfg", "fit", tmp_path)
    assert calls == [("cfg", "fit", tmp_path, 150, 42)]


def test_joint_training_forces_both_searches_off_without_editing_yaml(tmp_path, monkeypatch):
    task = yaml.safe_load((ROOT / "config_regression.yaml").read_text(encoding="utf-8"))
    shared = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    task["tuning"]["enabled"] = shared["tuning"]["enabled"] = True
    config_path = tmp_path / "config_regression.yaml"
    shared_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(task), encoding="utf-8")
    shared_path.write_text(yaml.safe_dump(shared), encoding="utf-8")
    calls = []

    def classifier(command, **kwargs):
        assert Path(command[1]).name == "main_teste2.py"
        effective = yaml.safe_load(Path(command[2]).read_text(encoding="utf-8"))
        assert effective["model"] == shared["model"]
        assert effective["tuning"]["enabled"] is False
        calls.append("classification")

    monkeypatch.setattr(joint.subprocess, "run", classifier)
    monkeypatch.setattr(joint.regression_main, "main", lambda argv: calls.append(parse_args(argv).stage))
    joint.main(["--config", str(config_path)])
    assert calls == ["classification", "default"]
    assert yaml.safe_load(shared_path.read_text(encoding="utf-8")) == shared
    assert yaml.safe_load(config_path.read_text(encoding="utf-8")) == task


def test_joint_predict_only_uses_existing_models(tmp_path, monkeypatch):
    config = regression.load_regression_config(ROOT / "config_regression.yaml")
    config["regression"]["results_dir"] = str(tmp_path / "regression")
    config["regression"]["combined_path"] = str(tmp_path / "combined.csv")
    monkeypatch.setattr(joint, "load_regression_config", lambda path: config)
    monkeypatch.setattr(joint.subprocess, "run", lambda *a, **k: pytest.fail("Unexpected training"))
    monkeypatch.setattr(joint.regression_main, "main", lambda *a: pytest.fail("Unexpected training"))
    source = tmp_path / "new.csv"
    rows = pd.read_csv(ROOT / config["data"]["test_path"]).sample(35, random_state=8)
    rows.to_csv(source, index=False)
    joint.main(["predict", "--input", str(source)])
    combined = pd.read_csv(next(tmp_path.glob("combined_predictions_*.csv")))
    decisions = pd.read_csv(next(tmp_path.glob("submission_classification_*.csv")))
    spend = pd.read_csv(next((tmp_path / "regression").glob("submission_*.csv")))
    assert not (tmp_path / "combined.csv").exists()
    assert combined.ID.tolist() == rows.ID.tolist()
    pd.testing.assert_frame_equal(decisions, combined[["ID", "repeat_purchase_90d"]])
    expected = combined.loc[combined.repeat_purchase_90d.eq(1), ["ID", "spend_next_90d"]]
    pd.testing.assert_frame_equal(spend, expected.reset_index(drop=True))


def test_delivered_model_and_predictions(config):
    model_path = ROOT / config["regression"]["model_path"]
    folder = ROOT / config["regression"]["results_dir"]
    artifact = joblib.load(model_path)
    assert artifact["stage"] == "configured" and artifact["n_trials"] == 0
    assert artifact["selected_model"] == "random_forest"
    assert artifact["estimator_params"]["n_estimators"] == 135
    record = load_parameters(folder / "best_parameters.json")
    assert record["model_sha256"] == digest(model_path)
    assert artifact["selected_features"] == feature_report(artifact["pipeline"]).query("selected").feature.tolist()
    inputs = pd.read_csv(ROOT / config["data"]["test_path"]).sample(frac=1, random_state=5)
    decisions, _ = classifier_decisions(config, inputs)
    result, combined = prediction_frames(config, artifact["pipeline"], inputs, decisions)
    expected = pd.read_csv(ROOT / config["regression"]["combined_path"])
    pd.testing.assert_frame_equal(
        combined.set_index("ID").sort_index(), expected.set_index("ID").sort_index(),
        rtol=1e-10, atol=1e-8,
    )
    assert combined.ID.tolist() == inputs.ID.tolist()
    assert combined.spend_next_90d.notna().equals(combined.repeat_purchase_90d.eq(1))
    assert list(result) == ["ID", "spend_next_90d"]
    assert result.ID.is_unique and len(result) == decisions.repeat_purchase_90d.sum()
    assert result.spend_next_90d.ge(0).all() and np.isfinite(result.spend_next_90d).all()
    first = inputs.loc[inputs.ID.eq(result.ID.iloc[0])]
    single = predict_single_purchase(artifact["pipeline"], first, config, 1)
    assert single["spend_next_90d"] == pytest.approx(result.spend_next_90d.iloc[0])
