"""Run the prepare visa patches workflow."""

from pathlib import Path

from pcb_inspection.cli import run

if __name__ == "__main__":
    run("patch_dataset", "prepare_patches", Path(__file__).resolve().parents[1])
