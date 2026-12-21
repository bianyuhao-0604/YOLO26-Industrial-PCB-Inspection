"""Command-line adapter shared by executable workflows."""

import argparse
import importlib
import logging
from multiprocessing import freeze_support
from pathlib import Path


def run(
    module: str, function: str, root: Path, *, device: bool = False, preset: str | None = None
) -> None:
    """Parse invocation options before importing optional ML dependencies."""
    freeze_support()
    parser = argparse.ArgumentParser(description=function.replace("_", " "))
    parser.add_argument(
        "--root", type=Path, default=root, help="Workspace for datasets, weights and results."
    )
    if device:
        parser.add_argument("--device", default="0", help="CUDA index or cpu.")
    if preset is not None:
        parser.add_argument("--config", type=Path, help="Override the bundled experiment YAML.")
        parser.add_argument(
            "--show-config",
            action="store_true",
            help="Print resolved parameters and exit before loading YOLO.",
        )
    options = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    kwargs = {}
    if device:
        raw = options.device
        kwargs["device"] = int(raw) if raw.isdecimal() else raw
    if preset is not None:
        default = root / "configs" / "train" / f"{preset}.yaml"
        kwargs["config"] = options.config.resolve() if options.config else default
        kwargs["show_config"] = options.show_config
    command = getattr(importlib.import_module(f"pcb_inspection.{module}"), function)
    command(options.root.resolve(), **kwargs)
