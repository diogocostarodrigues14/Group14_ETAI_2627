from datetime import datetime
from pathlib import Path

import yaml
from src.eda import clean_dataset, headlines, load_config, load_data, run_eda_tables
from src.preprocessing import add_engineered_features, drop_duplicate_rows, drop_empty_rows, split_features_target
from src.preprocessing import split_features_target


def load_config() -> dict:
    # usa "config.yaml" por defeito
    config_path = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def main():
    config = load_config()
    run = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_type = config["model"]["type"]
    train_path = config["data"].get("train_path") or config["data"]["path"]
    test_path = config["data"].get("test_path")
        
    df = load_data(train_path)

    df_clean, n_empty = drop_empty_rows(df, min_missing_share=0.9)
    
    df_clean = clean_dataset(df_clean, config["diagnostics"])
    df_clean = drop_duplicate_rows(df_clean, id_column=config["data"].get("id_column")) # only on train
    
    print(df_clean.columns.tolist())
    
    if config["preprocessing"].get("add_engineered_features", False):
        df_clean = add_engineered_features(df_clean)
    
    mnar_sources = config["preprocessing"].get("mnar_indicator_sources", [])
    X, y, extras = split_features_target(df_clean, config["data"], mnar_sources)
        
    X_dev, y_dev, extras_dev = X, y, extras
    df_test = load_data(test_path)
    df_test_clean = clean_dataset(df_test, config["diagnostics"])
    X_test, y_test, extras_test = split_features_target(df_test_clean, config["data"], mnar_sources)


if __name__ == "__main__":
    main()
