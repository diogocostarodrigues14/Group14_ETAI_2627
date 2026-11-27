import argparse
import os

import joblib
import pandas as pd
import yaml

from src.preprocessing import add_engineered_features, clean_dataset, split_features_target


def predict(
    df: pd.DataFrame,
    pipeline,
    config: dict,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Preprocess raw rows and return their IDs, probabilities, and predictions."""
    clean = clean_dataset(df, config["diagnostics"])
    preprocessing = config.get("preprocessing", {})
    if preprocessing.get("add_engineered_features", False):
        clean = add_engineered_features(clean)

    mnar_sources = preprocessing.get("mnar_indicator_sources", [])
    X, _ = split_features_target(clean, config["data"], mnar_sources)
    probabilities = pipeline.predict_proba(X)[:, 1]

    id_column = config["diagnostics"].get(
        "id_column",
        config["data"].get("id_column", "ID"),
    )
    if id_column not in clean.columns:
        raise KeyError(f"ID column not found after preprocessing: {id_column}")

    return pd.DataFrame({
        id_column: clean[id_column].to_numpy(),
        "probability": probabilities,
        "prediction": (probabilities >= threshold).astype(int),
    })


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict rows with a saved yearly-CV model."
    )
    parser.add_argument("input", help="CSV containing the model input columns.")
    parser.add_argument("output", nargs="?", default="submission.csv")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument(
        "--model",
        help="Optional model artifact path; defaults to output.model_path in config.",
    )
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    model_path = args.model or config.get("output", {}).get(
        "model_path",
        "models/model.joblib",
    )
    artifact = joblib.load(model_path)
    if isinstance(artifact, dict) and "pipeline" in artifact:
        pipeline = artifact["pipeline"]
        threshold = float(artifact["threshold"])
    else:
        pipeline = artifact
        threshold = float(config.get("threshold", 0.5))

    predictions = predict(
        pd.read_csv(args.input),
        pipeline,
        config,
        threshold=threshold,
    )
    id_column = config["diagnostics"].get(
        "id_column",
        config["data"].get("id_column", "ID"),
    )
    target_column = config["data"]["target"]
    submission = predictions[[id_column, "prediction"]].rename(
        columns={"prediction": target_column}
    )
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    submission.to_csv(args.output, index=False)
    print(f"Submission with {len(submission)} rows saved -> {args.output}")


if __name__ == "__main__":
    main()
