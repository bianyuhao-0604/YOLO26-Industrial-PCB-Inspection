"""Run the overfit test workflow."""

from pathlib import Path

from pcb_inspection.cli import run

if __name__ == "__main__":
    run("training", "overfit", Path(__file__).resolve().parents[2], device=True)
