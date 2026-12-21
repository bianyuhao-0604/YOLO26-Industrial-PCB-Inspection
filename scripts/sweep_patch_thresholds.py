"""Run the sweep patch thresholds workflow."""

from pathlib import Path

from pcb_inspection.cli import run

if __name__ == "__main__":
    run("evaluation", "sweep_thresholds", Path(__file__).resolve().parents[1])
