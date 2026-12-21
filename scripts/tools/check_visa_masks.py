"""Run the check visa masks workflow."""

from pathlib import Path

from pcb_inspection.cli import run

if __name__ == "__main__":
    run("data_checks", "check_masks", Path(__file__).resolve().parents[2])
