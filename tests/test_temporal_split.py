import unittest

import pandas as pd

from src.temporal_split import YearlyExpandingWindowSplit


class YearlyExpandingWindowSplitTests(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame({
            "purchase_date": pd.date_range("2019-01-01", "2022-12-31", freq="D")
        })

    def test_starts_after_two_years_and_validates_each_following_year(self):
        splitter = YearlyExpandingWindowSplit(initial_train_years=2, gap_days=90)
        splits = list(splitter.split(self.X))

        self.assertEqual(splitter.validation_years(self.X), [2021, 2022])
        self.assertEqual(len(splits), 2)
    
        first_train, first_validation = splits[0]
        self.assertTrue((self.X.iloc[first_train]["purchase_date"] < "2020-10-03").all())
        self.assertEqual(
            set(self.X.iloc[first_validation]["purchase_date"].dt.year),
            {2021},
        )

    def test_training_window_expands_and_keeps_ninety_day_gap(self):
        splitter = YearlyExpandingWindowSplit(initial_train_years=2, gap_days=90)
        first_train, second_train = [
            train_indices for train_indices, _ in splitter.split(self.X)
        ]

        self.assertLess(len(first_train), len(second_train))
        self.assertLess(
            self.X.iloc[second_train]["purchase_date"].max(),
            pd.Timestamp("2021-10-03"),
        )

    def test_rejects_missing_dates(self):
        splitter = YearlyExpandingWindowSplit()
        X = pd.DataFrame({"purchase_date": [pd.Timestamp("2019-01-01"), pd.NaT]})

        with self.assertRaisesRegex(ValueError, "missing or invalid dates"):
            list(splitter.split(X))


if __name__ == "__main__":
    unittest.main()
