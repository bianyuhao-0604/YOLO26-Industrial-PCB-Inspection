"""Run the check model workflow."""

from pathlib import Path

from pcb_inspection.cli import run

if __name__ == "__main__":
    run("models", "check_model", Path(__file__).resolve().parents[2])
