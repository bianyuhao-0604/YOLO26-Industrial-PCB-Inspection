"""Logging for workflow progress and metrics."""

import logging


def log(*values: object) -> None:
    """Log a human-readable status line."""
    logging.getLogger("pcb_inspection").info("%s", " ".join(map(str, values)))
