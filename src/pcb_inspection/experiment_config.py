"""Read executable experiment configurations (JSON-compatible YAML 1.2)."""

import json
from pathlib import Path
from typing import Any


def load_experiment(path: Path) -> dict[str, Any]:
    """Load an experiment and keep provenance fields separate from train kwargs."""
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: expected JSON-compatible YAML: {exc}") from exc
    if not isinstance(config, dict):
        raise TypeError(f"{path}: configuration must be a mapping")
    for key in ("initial_weights", "dataset_yaml", "run_name"):
        if not isinstance(config.get(key), str) or not config[key]:
            raise ValueError(f"{path}: missing or invalid {key}")
    train = config.get("train")
    if not isinstance(train, dict) or not {"epochs", "imgsz", "batch"} <= train.keys():
        raise ValueError(f"{path}: train must define epochs, imgsz and batch")
    reserved = {"model", "data", "device", "project", "name"} & train.keys()
    if reserved:
        raise ValueError(f"{path}: training options reserved by the launcher: {reserved}")
    return config
