import unittest

import numpy as np
import pandas as pd

from src.custom_transformers import PercentileCapper


class PercentileCapperTests(unittest.TestCase):
    def test_learns_cap_from_training_data_and_preserves_missing_values(self):
        train = pd.DataFrame({
            "amount": list(range(1, 101)),
            "other": [5] * 100,
        })
        validation = pd.DataFrame({
            "amount": [500.0, np.nan],
            "other": [7, 8],
        })

        capper = PercentileCapper(columns=["amount"], quantile=0.99)
        transformed = capper.fit(train).transform(validation)

        self.assertAlmostEqual(capper.upper_bounds_["amount"], 99.01)
        self.assertEqual(transformed.loc[0, "amount"], 99.01)
        self.assertTrue(pd.isna(transformed.loc[1, "amount"]))
        self.assertEqual(transformed["other"].tolist(), [7, 8])


if __name__ == "__main__":
    unittest.main()
