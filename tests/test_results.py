import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.results import save_run, save_scores
from src.tuning_yearly import tuning_report


class SaveScoresTests(unittest.TestCase):
    def test_sorts_all_runs_by_mean_score_descending(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "runs.csv"
            save_scores(str(path), {"run": "first", "mean": 0.7})
            save_scores(str(path), {"run": "second", "mean": 0.9})
            runs = save_scores(str(path), {"run": "third", "mean": 0.8})

            self.assertEqual(runs["run"].tolist(), ["second", "third", "first"])
            self.assertEqual(
                runs["mean"].tolist(),
                [0.9, 0.8, 0.7],
            )

    def test_yearly_tuning_report_does_not_claim_a_fixed_fold_count(self):
        config = {
            "model": {"type": "xgboost", "params": {}},
            "preprocessing": {"encoder": "onehot", "scaler": "robust"},
            "cv": {"metrics": [], "selection_metric": "f1"},
            "yearly_cv": {
                "date_column": "purchase_date",
                "initial_train_years": 4,
                "inner_initial_train_years": 1,
                "gap_days": 90,
                "validation_years": list(range(2019, 2026)),
            },
            "tuning": {
                "enabled": True,
                "n_trials": 40,
                "n_splits": 5,
                "random_state": 42,
            },
            "feature_selection": {"enabled": False},
            "data": {},
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            path = save_run(temp_dir, "test", config, "")
            report = Path(path).read_text(encoding="utf-8")

        self.assertIn("fold count varies by outer period", report)
        self.assertNotIn("40 trials x 5 folds", report)

    def test_tuning_report_separates_partial_year_from_honest_mean(self):
        class Study:
            trials = [object()]
            best_params = {}
            best_value = 0.8

            def trials_dataframe(self, attrs):
                return pd.DataFrame({"number": [0], "value": [0.8]})

        scores = pd.DataFrame({
            "validation_year": [2022, 2023, 2024],
            "inner_best": [0.6, 0.7, 0.99],
            "validation": [0.5, 0.7, 0.9],
        })

        report = tuning_report(
            Study(),
            scores,
            "f1",
            partial_year=2024,
        )

        self.assertIn("honest outer score, complete years", report)
        self.assertIn("0.600 ± 0.141", report)
        self.assertIn("partial year 2024 outer score", report)
        self.assertIn("= 0.900", report)


if __name__ == "__main__":
    unittest.main()
