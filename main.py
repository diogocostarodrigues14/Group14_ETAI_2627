"""Train both configured models without tuning, or predict with the saved pair."""

import argparse
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

import regression_main
from src.regression import load_regression_config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", choices=("train", "predict"), default="train")
    parser.add_argument("--config", type=Path, default=Path("config_regression.yaml"))
    parser.add_argument("--input", type=Path, help="Alternative input CSV for predict.")
    args = parser.parse_args(argv)
    config = load_regression_config(args.config)
    if args.command == "predict":
        return regression_main.predict_saved(config, input_path=args.input, joint=True)
    if args.input:
        parser.error("--input is only available for predict.")

    root = config["project_root"]
    shared = root / config["shared_config"]
    classification = yaml.safe_load(shared.read_text(encoding="utf-8"))
    # Keep the classifier's existing entry point and its original YAML unchanged.
    with TemporaryDirectory() as work:
        if classification["tuning"]["enabled"]:
            classification["tuning"]["enabled"] = False
            shared = Path(work) / "config.yaml"
            shared.write_text(yaml.safe_dump(classification, allow_unicode=True), encoding="utf-8")
        print("Classification | tuning off", flush=True)
        subprocess.run([sys.executable, str(root / "classification_main.py"), str(shared)], cwd=root, check=True)
    print("Conditional spend | tuning off", flush=True)
    regression_main.main(["run", "--config", str(args.config), "--no-tuning"])


if __name__ == "__main__":
    main()
