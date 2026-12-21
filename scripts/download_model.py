"""Run the download model workflow."""

from pathlib import Path

from pcb_inspection.cli import run

if __name__ == "__main__":
    run("models", "download_model", Path(__file__).resolve().parents[1])
