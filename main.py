"""Train the pursuit team with a YAML experiment config."""

from __future__ import annotations

import argparse

from config import load_config
from train.train import train_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to an experiment YAML file")
    args = parser.parse_args()
    train_model(load_config(args.config))


if __name__ == "__main__":
    main()
