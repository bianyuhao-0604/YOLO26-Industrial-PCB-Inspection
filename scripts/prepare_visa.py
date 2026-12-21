"""Run the prepare visa workflow."""

from pathlib import Path

from pcb_inspection.cli import run

if __name__ == "__main__":
    run("datasets", "prepare_visa", Path(__file__).resolve().parents[1])
