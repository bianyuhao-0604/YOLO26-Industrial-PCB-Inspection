"""Run the validate visa workflow."""

from pathlib import Path

from pcb_inspection.cli import run

if __name__ == "__main__":
    run("training", "validate_baseline", Path(__file__).resolve().parents[1], device=True)
