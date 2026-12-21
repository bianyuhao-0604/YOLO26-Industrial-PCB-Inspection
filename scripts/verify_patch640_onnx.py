"""Run the verify patch640 onnx workflow."""

from pathlib import Path

from pcb_inspection.cli import run

if __name__ == "__main__":
    run("onnx_validation", "verify_patch640", Path(__file__).resolve().parents[1], device=True)
