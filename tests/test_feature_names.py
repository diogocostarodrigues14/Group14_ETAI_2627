import unittest

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.custom_transformers import TemporalTargetEncoder


class FeatureNamesTests(unittest.TestCase):
    def test_column_transformer_names_include_expanded_and_target_encoded_features(self):
        X = pd.DataFrame({
            "amount": [1.0, 2.0, 3.0, 4.0],
            "channel": ["web", "store", "web", "store"],
            "region": ["north", "south", "south", "north"],
        })
        y = pd.Series([0, 1, 0, 1])
        transformer = ColumnTransformer([
            ("numeric", "passthrough", ["amount"]),
            (
                "categorical_onehot",
                Pipeline([("encode", OneHotEncoder(sparse_output=False))]),
                ["channel"],
            ),
            (
                "categorical_target",
                Pipeline([("encode", TemporalTargetEncoder())]),
                ["region"],
            ),
        ])

        transformer.fit(X, y)

        self.assertEqual(
            transformer.get_feature_names_out().tolist(),
            [
                "numeric__amount",
                "categorical_onehot__channel_store",
                "categorical_onehot__channel_web",
                "categorical_target__region",
            ],
        )


if __name__ == "__main__":
    unittest.main()
