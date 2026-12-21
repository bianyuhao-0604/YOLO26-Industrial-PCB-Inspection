"""Run the evaluate patch640 workflow."""

from pathlib import Path

from pcb_inspection.cli import run

if __name__ == "__main__":
    run("evaluation", "evaluate_patch640", Path(__file__).resolve().parents[1], device=True)
