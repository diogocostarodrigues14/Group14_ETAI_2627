import unittest

import numpy as np
import pandas as pd

from src.custom_transformers import CustomerRepurchaseRate


def _frame(rows):
    return pd.DataFrame(rows, columns=["customer_id", "purchase_date"]).assign(
        purchase_date=lambda df: pd.to_datetime(df["purchase_date"])
    )


class CustomerRepurchaseRateTests(unittest.TestCase):
    def setUp(self):
        self.X = _frame([
            ("A", "2023-01-10"),
            ("A", "2023-05-05"),
            ("A", "2023-11-20"),
            ("A", "2024-03-15"),
            ("A", "2024-08-20"),   # menos de 90 dias antes de 2024-10-01
            ("A", "2024-10-01"),
            ("B", "2024-10-01"),   # cliente sem histórico
        ])
        self.y = pd.Series([1, 1, 0, 1, 0, 1, 0])

    def test_uses_only_purchases_older_than_lag(self):
        out = CustomerRepurchaseRate().fit_transform(self.X, self.y)

        # Compra de 2024-10-01 do cliente A: entram só as 4 primeiras (3 em 4 voltaram).
        self.assertAlmostEqual(out["customer_repurchase_rate_90d"].iloc[5], 0.75)
        # Primeira compra de A e cliente B: sem histórico conhecido.
        self.assertTrue(np.isnan(out["customer_repurchase_rate_90d"].iloc[0]))
        self.assertTrue(np.isnan(out["customer_repurchase_rate_90d"].iloc[6]))

    def test_future_and_recent_labels_never_change_the_value(self):
        base = CustomerRepurchaseRate().fit_transform(self.X, self.y)
        y_changed = self.y.copy()
        y_changed.iloc[4] = 1 - y_changed.iloc[4]   # compra recente (< 90 dias)
        y_changed.iloc[5] = 1 - y_changed.iloc[5]   # a própria linha

        changed = CustomerRepurchaseRate().fit_transform(self.X, y_changed)

        self.assertEqual(
            base["customer_repurchase_rate_90d"].iloc[5],
            changed["customer_repurchase_rate_90d"].iloc[5],
        )

    def test_transform_uses_only_training_history(self):
        train_X, train_y = self.X.iloc[:4], self.y.iloc[:4]
        new_rows = _frame([("A", "2026-01-01"), ("C", "2026-01-01")])

        out = CustomerRepurchaseRate().fit(train_X, train_y).transform(new_rows)

        self.assertAlmostEqual(out["customer_repurchase_rate_90d"].iloc[0], 0.75)
        self.assertTrue(np.isnan(out["customer_repurchase_rate_90d"].iloc[1]))


if __name__ == "__main__":
    unittest.main()
