"""Synthetic geometry, voting and metric tests."""

import numpy as np
import pytest

from pcb_inspection.inference import get_semantic_mask
from pcb_inspection.metrics import binary_iou, calculate_confusion, calculate_metrics
from pcb_inspection.tiling import coordinates, fuse_votes, get_positions, threshold_votes


@pytest.mark.parametrize("length,expected", [(640, [0]), (641, [0, 1]), (1358, [0, 480, 718])])
def test_positions_and_complete_coverage(length, expected):
    assert get_positions(length) == expected
    covered = np.zeros(length, dtype=bool)
    for x in expected:
        covered[x : x + 640] = True
    assert covered.all()


def test_nonstandard_edges():
    assert coordinates(1070, 1120) == [(0, 0), (480, 0), (0, 430), (480, 430)]
    with pytest.raises(ValueError):
        get_positions(639)


def test_hann_overlap_and_boundary():
    z = np.zeros((640, 640), dtype=np.uint8)
    p = np.ones_like(z)
    got = fuse_votes((640, 1120), [(0, 0, z), (480, 0, p)])
    assert got[0, 500] == pytest.approx(0.5)
    w = np.hanning(640)
    assert got[320, 550] == pytest.approx(
        max(w[320] * w[70], 0.05) / (max(w[320] * w[550], 0.05) + max(w[320] * w[70], 0.05))
    )
    assert got[0, 0] == 0 and got[-1, -1] == 1
    with pytest.raises(RuntimeError, match="Uncovered"):
        fuse_votes((640, 1120), [(0, 0, z)])


@pytest.mark.parametrize("threshold,expected", [(0, [1, 1, 1]), (0.5, [0, 1, 1]), (1, [0, 0, 1])])
def test_threshold_inclusive(threshold, expected):
    np.testing.assert_array_equal(threshold_votes(np.array([0, 0.5, 1]), threshold), expected)


def test_invalid_threshold():
    with pytest.raises(ValueError):
        threshold_votes(np.array([0.5]), float("nan"))


def test_metric_values():
    gt = np.array([[1, 1, 1, 0, 0, 0]])
    pred = np.array([[1, 0, 0, 1, 0, 0]])
    cm = calculate_confusion(gt, pred)
    np.testing.assert_array_equal(cm, [1, 1, 2, 2])
    m = calculate_metrics(cm)
    assert m["Defect_IoU"] == pytest.approx(1 / 4)
    assert m["Dice"] == pytest.approx(2 / 5)
    assert m["Precision"] == pytest.approx(1 / 2)
    assert m["Recall"] == pytest.approx(1 / 3)


def test_empty_conventions():
    empty = np.zeros((3, 3), dtype=np.uint8)
    assert binary_iou(empty, empty) == 1
    m = calculate_metrics(calculate_confusion(empty, empty))
    assert m["Defect_IoU"] == m["Dice"] == m["Precision"] == m["Recall"] == 0


def test_missing_semantic_mask():
    from types import SimpleNamespace

    with pytest.raises(RuntimeError, match="no semantic"):
        get_semantic_mask(SimpleNamespace(semantic_mask=None), (2, 2))
