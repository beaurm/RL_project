"""Load experiment settings from YAML."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError("The config file must contain a YAML mapping.")
    for section in ("experiment_name", "environment", "training", "evaluation"):
        if section not in config:
            raise ValueError(f"Missing config section: {section}")
    if not isinstance(config["experiment_name"], str) or not config["experiment_name"].strip():
        raise ValueError("experiment_name must be a non-empty string.")
    if Path(config["experiment_name"]).name != config["experiment_name"]:
        raise ValueError("experiment_name must be a folder name, not a path.")
    return config
