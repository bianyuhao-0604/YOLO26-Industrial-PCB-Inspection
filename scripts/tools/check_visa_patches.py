"""Run the check visa patches workflow."""

from pathlib import Path

from pcb_inspection.cli import run

if __name__ == "__main__":
    run("data_checks", "preview_patches", Path(__file__).resolve().parents[2])
