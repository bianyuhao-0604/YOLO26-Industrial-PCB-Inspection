"""Run the test visa balanced workflow."""

from pathlib import Path

from pcb_inspection.cli import run

if __name__ == "__main__":
    run("training", "validate_balanced", Path(__file__).resolve().parents[1], device=True)
