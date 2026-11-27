import unittest

import pandas as pd

from src.preprocessing import add_engineered_features


class EngineeredCalendarFeatureTests(unittest.TestCase):
    def test_creates_month_and_quarter_without_year_feature(self):
        frame = pd.DataFrame({
            "purchase_date": ["2024-01-15", "2024-04-15", "2024-12-15"],
            "days_since_previous_purchase": [30, 60, 90],
            "prior_mean_gap_days": [30, 60, 90],
            "purchase_count_90d": [1, 2, 3],
            "purchase_count_365d": [2, 3, 4],
            "spend_90d": [100, 200, 300],
            "spend_365d": [400, 500, 600],
            "Total a Pagar": [50, 100, 150],
            "prior_mean_purchase_value": [45, 90, 135],
            "commercial_zone": ["A", "B", "C"],
            "transport_method": ["x", "y", "z"],
        })

        result = add_engineered_features(frame)

        self.assertEqual(result["purchase_month"].tolist(), [1, 4, 12])
        self.assertEqual(result["purchase_quarter"].tolist(), [1, 2, 4])
        self.assertNotIn("purchase_year", result.columns)


if __name__ == "__main__":
    unittest.main()
