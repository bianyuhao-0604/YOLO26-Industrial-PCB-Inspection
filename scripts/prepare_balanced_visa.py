"""Run the prepare balanced visa workflow."""

from pathlib import Path

from pcb_inspection.cli import run

if __name__ == "__main__":
    run("datasets", "prepare_balanced", Path(__file__).resolve().parents[1])
