"""Binary pixel metrics shared by evaluation and ONNX validation."""

import numpy as np


def calculate_confusion(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Return pixel counts in TP, FP, FN, TN order."""
    if gt.shape != pred.shape:
        raise ValueError("Prediction and target shapes differ")

    gt = gt == 1
    pred = pred == 1

    tp = np.count_nonzero(gt & pred)

    fp = np.count_nonzero(~gt & pred)

    fn = np.count_nonzero(gt & ~pred)

    tn = np.count_nonzero(~gt & ~pred)

    return np.array([tp, fp, fn, tn], dtype=np.int64)


def calculate_metrics(cm: np.ndarray) -> dict[str, float | int]:
    """Compute historical binary segmentation metrics from global counts."""

    tp, fp, fn, tn = map(int, cm)

    eps = 1e-12

    defect_iou = tp / (tp + fp + fn + eps)

    background_iou = tn / (tn + fp + fn + eps)

    precision = tp / (tp + fp + eps)

    recall = tp / (tp + fn + eps)

    dice = 2 * tp / (2 * tp + fp + fn + eps)

    pixel_acc = (tp + tn) / (tp + tn + fp + fn + eps)

    return {
        "Defect_IoU": defect_iou,
        "Background_IoU": background_iou,
        "mIoU": (defect_iou + background_iou) / 2,
        "Precision": precision,
        "Recall": recall,
        "Dice": dice,
        "Pixel_Accuracy": pixel_acc,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
    }


def binary_iou(a: np.ndarray, b: np.ndarray) -> float:
    """Measure defect-mask agreement; two empty masks agree fully."""

    intersection = np.count_nonzero((a == 1) & (b == 1))

    union = np.count_nonzero((a == 1) | (b == 1))

    if union == 0:
        return 1.0

    return intersection / union
