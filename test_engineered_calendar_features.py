import unittest

import numpy as np
import pandas as pd

from src.preprocessing import add_engineered_features, build_preprocessor2


class EngineeredCalendarFeatureTests(unittest.TestCase):
    def test_creates_month_and_quarter_without_year_feature(self):
        frame = pd.DataFrame({
            "purchase_date": ["2024-01-05", "2024-04-15", "2024-12-31"],
            "days_since_previous_purchase": [30, 60, 90],
            "prior_mean_gap_days": [30, 60, 90],
            "purchase_count_90d": [1, 2, 3],
            "purchase_count_365d": [2, 3, 4],
            "spend_90d": [100, 200, 300],
            "spend_365d": [400, 500, 600],
            "spend_180d": [500, 600, 700],
            "Total a Pagar": [50, 100, 150],
            "prior_mean_purchase_value": [45, 90, 135],
            "commercial_zone": ["A", "B", "C"],
            "transport_method": ["x", "y", "z"],
        })

        result = add_engineered_features(frame)

        self.assertEqual(result["purchase_month"].tolist(), [1, 4, 12])
        self.assertEqual(result["purchase_quarter"].tolist(), [1, 2, 4])
        self.assertEqual(
            result["purchase_day_of_week"].tolist(),
            ["Friday", "Monday", "Tuesday"],
        )
        self.assertEqual(result["is_month_boundary"].tolist(), [1, 0, 1])
        self.assertNotIn("purchase_year", result.columns)
        self.assertAlmostEqual(result.loc[0, "spend_recent_share_90d"], 100 / 500)

    def test_month_boundary_flag_covers_first_and_last_five_days(self):
        frame = pd.DataFrame({
            "purchase_date": ["2024-01-06", "2024-02-24", "2024-02-25"],
            "days_since_previous_purchase": [30, 30, 30],
            "prior_mean_gap_days": [30, 30, 30],
            "purchase_count_90d": [1, 1, 1],
            "purchase_count_365d": [2, 2, 2],
            "spend_90d": [10, 10, 10],
            "spend_180d": [20, 20, 20],
            "Total a Pagar": [10, 10, 10],
            "prior_mean_purchase_value": [10, 10, 10],
            "commercial_zone": ["A", "A", "A"],
            "transport_method": ["x", "x", "x"],
        })

        result = add_engineered_features(frame)

        self.assertEqual(result["is_month_boundary"].tolist(), [0, 0, 1])

    def test_share_only_replaces_zero_denominator_and_preserves_missing(self):
        frame = pd.DataFrame({
            "days_since_previous_purchase": [30, 30, 30],
            "prior_mean_gap_days": [30, 30, 30],
            "purchase_count_90d": [0, 1, 1],
            "purchase_count_365d": [0, 1, 1],
            "spend_90d": [0, 100, 2.24],
            "spend_365d": [0, float("nan"), float("nan")],
            "spend_180d": [0, float("nan"), 2.24],
            "Total a Pagar": [50, 100, 10],
            "prior_mean_purchase_value": [45, 90, 10],
            "commercial_zone": ["A", "B", "C"],
            "transport_method": ["x", "y", "z"],
        })

        result = add_engineered_features(frame)

        self.assertEqual(result.loc[0, "spend_recent_share_90d"], 0)
        self.assertTrue(pd.isna(result.loc[1, "spend_recent_share_90d"]))
        self.assertEqual(result.loc[2, "spend_recent_share_90d"], 1)

    def test_undefined_recency_ratio_uses_sentinel(self):
        frame = pd.DataFrame({
            "days_since_previous_purchase": [np.nan, 30, 30],
            "prior_mean_gap_days": [np.nan, 0, 10],
            "purchase_count_90d": [0, 0, 1],
            "purchase_count_365d": [0, 0, 1],
            "spend_90d": [0, 0, 10],
            "spend_180d": [0, 0, 20],
            "Total a Pagar": [10, 10, 10],
            "prior_mean_purchase_value": [10, 10, 10],
            "commercial_zone": ["A", "A", "A"],
            "transport_method": ["x", "x", "x"],
            "new_customer_flag": [1, 0, 0],
        })

        result = add_engineered_features(frame)

        self.assertEqual(result["recency_to_mean_gap_ratio"].tolist(), [-1, -1, 3])

    def test_pipeline_imputes_source_columns_before_engineering_ratio(self):
        preprocessor = build_preprocessor2({
            "encoder": "onehot",
            "scaler": "none",
            "numeric_features": ["recency_to_mean_gap_ratio"],
            "categorical_features": [],
            "imputation_strategies": {
                "days_since_previous_purchase": "expanding_median",
                "prior_mean_gap_days": "expanding_median",
            },
            "add_engineered_features": True,
        })
        frame = pd.DataFrame({
            "customer_id": [1, 2, 3, 4],
            "new_customer_flag": [0, 0, 1, 0],
            "purchase_date": pd.to_datetime([
                "2024-01-01", "2024-02-01", "2024-03-01", "2024-04-01",
            ]),
            "days_since_previous_purchase": [10, 40, np.nan, np.nan],
            "prior_mean_gap_days": [20, 10, np.nan, np.nan],
            "purchase_count_90d": [1, 2, 0, 0],
            "purchase_count_365d": [2, 3, 0, 0],
            "spend_90d": [10, 20, 0, 0],
            "spend_180d": [20, 40, 0, 0],
            "Total a Pagar": [10, 20, 30, 40],
            "prior_mean_purchase_value": [10, 20, 30, 40],
            "commercial_zone": ["A", "B", "C", "D"],
            "transport_method": ["x", "y", "z", "w"],
        })

        transformed = preprocessor.fit_transform(frame)

        np.testing.assert_allclose(
            transformed.ravel(),
            [0.5, 4.0, -1.0, 25 / 15],
        )


if __name__ == "__main__":
    unittest.main()
