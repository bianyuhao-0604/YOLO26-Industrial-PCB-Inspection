"""Opt-in checks against real VisA and both historical checkpoints."""

import csv
import os
from pathlib import Path

import numpy as np
import pytest

from pcb_inspection.inference import get_semantic_mask
from pcb_inspection.masks import read_mask
from pcb_inspection.metrics import binary_iou
from pcb_inspection.onnx_contract import check_contract
from pcb_inspection.splits import check_source_splits, image_paths


def workspace():
    return Path(os.environ["PCB_TEST_WORKSPACE"])


@pytest.mark.integration
def test_real_splits():
    base = workspace() / "datasets/visa_pcb/images"
    check_source_splits({split: image_paths(base / split) for split in ("train", "val", "test")})


@pytest.mark.integration
@pytest.mark.gpu
def test_archived_pt_onnx_parity():
    from ultralytics import YOLO

    root = workspace()
    models = root / "deployment/models"
    onnx = models / "yolo26n_visa_pcb_patch640.onnx"
    check_contract(onnx)
    pt_model = YOLO(str(models / "yolo26n_visa_pcb_patch640.pt"), task="semantic")
    onnx_model = YOLO(str(onnx), task="semantic")
    dataset = root / "datasets/visa_pcb_patch640"
    archive = Path(__file__).resolve().parents[1] / "reports/deployment/onnx_verification.csv"
    with archive.open(encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 20
    for row in rows:
        f = row["Image"]

        def run(model, device, filename):
            result = model.predict(
                source=str(dataset / "images/val" / filename),
                imgsz=640,
                device=device,
                verbose=False,
            )
            return get_semantic_mask(result[0], (640, 640))

        pt, ort = run(pt_model, 0, f), run(onnx_model, "cpu", f)
        gt = read_mask(dataset / "masks/val" / f)
        assert float(np.mean(pt == ort)) == float(row["Agreement"]), f
        assert binary_iou(pt, ort) == float(row["Prediction_IoU"]), f
        assert binary_iou(pt, gt) == float(row["PT_GT_IoU"]), f
        assert binary_iou(ort, gt) == float(row["ONNX_GT_IoU"]), f
