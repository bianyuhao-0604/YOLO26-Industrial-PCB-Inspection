"""Run the diagnose prediction workflow."""

from pathlib import Path

from pcb_inspection.cli import run

if __name__ == "__main__":
    run("evaluation", "diagnose_prediction", Path(__file__).resolve().parents[2], device=True)
