import unittest

import numpy as np
import pandas as pd

from src.evaluate_yearly import (
    select_threshold_by_oof_f1,
    threshold_scores_by_year,
    yearly_score_summary,
)


class ThresholdScoresByYearTests(unittest.TestCase):
    def test_ignores_rows_without_oof_predictions_and_reports_annual_f1(self):
        y = pd.Series([1, 0, 1, 0, 1])
        probabilities = np.array([0.8, 0.7, 0.8, 0.2, np.nan])
        dates = pd.to_datetime([
            "2022-02-01",
            "2022-03-01",
            "2023-02-01",
            "2023-03-01",
            "2023-04-01",
        ])

        result = threshold_scores_by_year(
            y,
            probabilities,
            dates,
            thresholds=[0.5],
        ).iloc[0]

        self.assertAlmostEqual(result["f1_2022"], 2 / 3)
        self.assertEqual(result["f1_2023"], 1.0)
        self.assertAlmostEqual(result["mean_year_f1"], (2 / 3 + 1.0) / 2)
        self.assertAlmostEqual(result["mean_complete_year_f1"], 2 / 3)
        self.assertEqual(result["f1_partial_year"], 1.0)

    def test_selects_threshold_by_pooled_oof_f1(self):
        scores = pd.DataFrame([
            {"threshold": 0.4, "oof_f1": 0.80, "mean_year_f1": 0.90},
            {"threshold": 0.5, "oof_f1": 0.82, "mean_year_f1": 0.75},
        ])

        selected = select_threshold_by_oof_f1(scores)

        self.assertEqual(selected["threshold"], 0.5)

    def test_yearly_summary_excludes_partial_year_from_primary_mean(self):
        scores = pd.DataFrame({
            "validation_year": [2022, 2023, 2024],
            "f1": [0.5, 0.7, 0.9],
        })

        summary = yearly_score_summary(scores, "f1", partial_year=2024)

        self.assertAlmostEqual(summary["mean"], 0.6)
        self.assertAlmostEqual(summary["std"], np.std([0.5, 0.7], ddof=1))
        self.assertEqual(summary["partial_score"], 0.9)

    def test_requires_at_least_one_oof_prediction(self):
        with self.assertRaisesRegex(ValueError, "No out-of-fold probabilities"):
            threshold_scores_by_year(
                [1],
                [np.nan],
                pd.to_datetime(["2023-01-01"]),
                thresholds=[0.5],
            )


if __name__ == "__main__":
    unittest.main()
