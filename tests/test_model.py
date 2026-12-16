import unittest

from sklearn.neural_network import MLPClassifier

from src.model import build_model


class BuildModelTests(unittest.TestCase):
    def test_builds_mlp_classifier_from_config(self):
        model = build_model({
            "type": "mlp",
            "params": {
                "hidden_layer_sizes": [32, 16],
                "alpha": 0.1,
                "random_state": 42,
            },
        })

        self.assertIsInstance(model, MLPClassifier)


if __name__ == "__main__":
    unittest.main()
