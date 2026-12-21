"""Run the train visa weighted 10 workflow."""

from pathlib import Path

from pcb_inspection.cli import run

if __name__ == "__main__":
    run("training", "train", Path(__file__).resolve().parents[1], device=True, preset="weighted_10")
