import unittest

import numpy as np
import pandas as pd

from src.custom_transformers import ImputadorTemporalAvancado


class ConditionalImputationTests(unittest.TestCase):
    def test_zeroes_only_flagged_missing_rows_without_affecting_temporal_medians(self):
        columns = [
            "prior_mean_purchase_value",
            "prior_min_purchase_value",
            "prior_max_purchase_value",
        ]
        frame = pd.DataFrame({
            "customer_id": ["observed", "new", "other_missing"],
            "new_customer_flag": [0, 1, 0],
            "prior_mean_purchase_value": [100.0, np.nan, np.nan],
            "prior_min_purchase_value": [80.0, np.nan, np.nan],
            "prior_max_purchase_value": [120.0, np.nan, np.nan],
        })
        imputer = ImputadorTemporalAvancado(
            dicionario_estrategias={
                column: "expanding_median" for column in columns
            },
            coluna_cliente="customer_id",
            new_customer_flag_column="new_customer_flag",
            zero_columns_when_new_customer=columns,
        )

        transformed = imputer.fit_transform(frame)

        self.assertEqual(transformed.loc[1, columns].tolist(), [0.0, 0.0, 0.0])
        self.assertEqual(
            transformed.loc[2, columns].tolist(),
            [100.0, 80.0, 120.0],
        )
        self.assertTrue(np.isnan(frame.loc[1, columns]).all())

    def test_transform_applies_same_conditional_rule_to_inference_rows(self):
        columns = ["prior_mean_purchase_value"]
        train = pd.DataFrame({
            "customer_id": ["observed"],
            "new_customer_flag": [0],
            "prior_mean_purchase_value": [100.0],
        })
        imputer = ImputadorTemporalAvancado(
            dicionario_estrategias={
                "prior_mean_purchase_value": "expanding_median"
            },
            coluna_cliente="customer_id",
            new_customer_flag_column="new_customer_flag",
            zero_columns_when_new_customer=columns,
        ).fit(train)
        inference = pd.DataFrame({
            "customer_id": ["new", "other_missing"],
            "new_customer_flag": [1, 0],
            "prior_mean_purchase_value": [np.nan, np.nan],
        })

        transformed = imputer.transform(inference)

        self.assertEqual(transformed["prior_mean_purchase_value"].tolist(), [0.0, 100.0])

    def test_flagged_history_fields_use_sentinel_instead_of_temporal_median(self):
        frame = pd.DataFrame({
            "customer_id": ["observed", "new", "other_missing"],
            "new_customer_flag": [0, 1, 0],
            "days_since_previous_purchase": [30.0, np.nan, np.nan],
            "prior_mean_gap_days": [10.0, np.nan, np.nan],
        })
        imputer = ImputadorTemporalAvancado(
            dicionario_estrategias={
                "days_since_previous_purchase": "expanding_median",
                "prior_mean_gap_days": "expanding_median",
            },
            coluna_cliente="customer_id",
            new_customer_flag_column="new_customer_flag",
            values_when_new_customer={
                "days_since_previous_purchase": -1,
                "prior_mean_gap_days": -1,
            },
        )

        transformed = imputer.fit_transform(frame)

        self.assertEqual(
            transformed.loc[1, ["days_since_previous_purchase", "prior_mean_gap_days"]].tolist(),
            [-1.0, -1.0],
        )
        self.assertEqual(
            transformed.loc[2, ["days_since_previous_purchase", "prior_mean_gap_days"]].tolist(),
            [30.0, 10.0],
        )

    def test_annual_spend_uses_prior_expanding_excess(self):
        frame = pd.DataFrame({
            "purchase_date": pd.to_datetime([
                "2020-01-01",
                "2020-01-02",
                "2020-01-03",
                "2020-01-04",
                "2020-01-05",
                "2020-01-06",
            ]),
            "customer_id": ["early", "a", "b", "c", "d", "new"],
            "new_customer_flag": [0, 0, 0, 0, 0, 1],
            "spend_180d": [80.0, 100.0, 150.0, 200.0, np.nan, 0.0],
            "spend_365d": [np.nan, 300.0, np.nan, 500.0, np.nan, np.nan],
        })
        imputer = ImputadorTemporalAvancado(
            dicionario_estrategias={
                "spend_365d": "median_excess_over_spend_180d",
            },
            new_customer_flag_column="new_customer_flag",
            zero_columns_when_new_customer=["spend_365d"],
        )

        transformed = imputer.fit_transform(frame)

        self.assertEqual(
            transformed["spend_365d"].tolist(),
            [80.0, 300.0, 350.0, 500.0, 375.0, 0.0],
        )
        self.assertEqual(transformed.loc[4, "spend_180d"], 125.0)
        inference = pd.DataFrame({
            "purchase_date": [
                pd.Timestamp("2020-01-07"),
                pd.NaT,
                pd.NaT,
            ],
            "customer_id": ["inference", "undated", "undated_missing_spend"],
            "new_customer_flag": [0, 0, 0],
            "spend_180d": [100.0, 70.0, np.nan],
            "spend_365d": [np.nan, np.nan, np.nan],
        })

        transformed_inference = imputer.transform(inference)

        self.assertEqual(
            transformed_inference["spend_365d"].tolist(),
            [350.0, 70.0, 0.0],
        )
        self.assertEqual(
            transformed_inference["spend_180d"].tolist(),
            [100.0, 70.0, 0.0],
        )

    def test_annual_spend_prefers_customer_excess_then_global_prior(self):
        frame = pd.DataFrame({
            "purchase_date": pd.to_datetime([
                "2020-01-01",
                "2020-01-02",
                "2020-01-03",
                "2020-01-04",
            ]),
            "customer_id": ["a", "b", "a", "c"],
            "spend_180d": [100.0, 1000.0, 120.0, 50.0],
            "spend_365d": [300.0, 3000.0, np.nan, np.nan],
        })
        imputer = ImputadorTemporalAvancado(
            dicionario_estrategias={
                "spend_365d": "median_excess_over_spend_180d",
            },
        )

        transformed = imputer.fit_transform(frame)

        self.assertEqual(
            transformed["spend_365d"].tolist(),
            [300.0, 3000.0, 320.0, 1150.0],
        )

        inference = pd.DataFrame({
            "purchase_date": pd.to_datetime(["2020-01-05", "2020-01-05"]),
            "customer_id": ["a", "c"],
            "spend_180d": [120.0, 50.0],
            "spend_365d": [np.nan, np.nan],
        })
        transformed_inference = imputer.transform(inference)

        self.assertEqual(
            transformed_inference["spend_365d"].tolist(),
            [320.0, 1150.0],
        )


if __name__ == "__main__":
    unittest.main()
