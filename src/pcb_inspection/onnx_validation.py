"""PCB inspection onnx validation workflows."""

from pathlib import Path

from .logging_utils import log as _log


def verify_patch640(root: Path, *, device: int | str = 0) -> None:
    """Run the verify patch640 workflow under root."""
    import numpy as np
    from ultralytics import YOLO

    from .inference import get_semantic_mask
    from .masks import read_mask, validate_mask
    from .metrics import binary_iou
    from .onnx_contract import check_contract

    # 1. 路径配置

    PT_PATH = root / "deployment" / "models" / "yolo26n_visa_pcb_patch640.pt"

    ONNX_PATH = root / "deployment" / "models" / "yolo26n_visa_pcb_patch640.onnx"

    IMAGE_DIR = root / "datasets" / "visa_pcb_patch640" / "images" / "val"

    MASK_DIR = root / "datasets" / "visa_pcb_patch640" / "masks" / "val"

    OUTPUT = root / "deployment" / "validation"

    OUTPUT.mkdir(parents=True, exist_ok=True)

    for path in [PT_PATH, ONNX_PATH, IMAGE_DIR, MASK_DIR]:
        if not path.exists():
            raise FileNotFoundError(path)

    # 2. 选择正负样本

    rng = np.random.default_rng(42)

    positive = []
    negative = []

    for mask_path in sorted(MASK_DIR.glob("*.png")):
        mask = read_mask(mask_path)

        if mask.shape != (640, 640):
            raise RuntimeError(mask_path)

        image_path = IMAGE_DIR / mask_path.name

        if not image_path.exists():
            raise FileNotFoundError(image_path)

        if np.any(mask == 1):
            positive.append(image_path)
        else:
            negative.append(image_path)

    if len(positive) < 10 or len(negative) < 10:
        raise RuntimeError("Not enough positive or negative patches")

    selected_positive = rng.choice(positive, size=10, replace=False)

    selected_negative = rng.choice(negative, size=10, replace=False)

    test_images = list(selected_positive) + list(selected_negative)

    _log("Positive samples:", len(selected_positive))
    _log("Negative samples:", len(selected_negative))

    # 3. 加载模型

    _log("\nLoading PyTorch model...")

    check_contract(ONNX_PATH, check_graph=False)
    pt_model = YOLO(str(PT_PATH))

    _log("\nLoading ONNX model...")

    onnx_model = YOLO(str(ONNX_PATH))

    # 4. 获取语义分割结果

    # 5. 指标计算

    # 6. 数值一致性验证

    agreements = []
    prediction_ious = []

    pt_gt_ious = []
    onnx_gt_ious = []

    rows = []

    def predict_one(model, image_path: Path, device: int | str) -> np.ndarray:
        result = model.predict(source=str(image_path), imgsz=640, device=device, verbose=False)[0]
        return get_semantic_mask(result, (640, 640))

    for index, image_path in enumerate(test_images, start=1):
        pred_pt = predict_one(pt_model, image_path, device=device)

        pred_onnx = predict_one(onnx_model, image_path, device="cpu")

        gt_path = MASK_DIR / image_path.name

        gt = validate_mask(read_mask(gt_path), shape=(640, 640), source=gt_path)

        # 两个模型输出之间的一致性
        agreement = np.mean(pred_pt == pred_onnx)

        pred_iou = binary_iou(pred_pt, pred_onnx)

        # 两个模型分别对照真实标签
        pt_iou = binary_iou(gt, pred_pt)

        onnx_iou = binary_iou(gt, pred_onnx)

        agreements.append(agreement)
        prediction_ious.append(pred_iou)

        pt_gt_ious.append(pt_iou)
        onnx_gt_ious.append(onnx_iou)

        rows.append(
            {
                "Image": image_path.name,
                "Agreement": agreement,
                "Prediction_IoU": pred_iou,
                "PT_GT_IoU": pt_iou,
                "ONNX_GT_IoU": onnx_iou,
            }
        )

        _log(
            f"[{index}/20] {image_path.name} "
            f"| Agreement={agreement:.6f} "
            f"| Prediction_IoU={pred_iou:.6f} "
            f"| PT_GT_IoU={pt_iou:.6f} "
            f"| ONNX_GT_IoU={onnx_iou:.6f}"
        )

    # 7. 输出总体结果

    _log("\n========== ONNX VERIFICATION ==========")

    _log("Mean Pixel Agreement:", np.mean(agreements))

    _log("Minimum Pixel Agreement:", np.min(agreements))

    _log("Mean Prediction IoU:", np.mean(prediction_ious))

    _log("Mean PT GT IoU:", np.mean(pt_gt_ious))

    _log("Mean ONNX GT IoU:", np.mean(onnx_gt_ious))

    _log("Mean GT IoU Difference:", np.mean(np.abs(np.array(pt_gt_ious) - np.array(onnx_gt_ious))))

    # 8. 保存报告

    import csv

    report_path = OUTPUT / "onnx_verification.csv"

    with open(report_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))

        writer.writeheader()
        writer.writerows(rows)

    _log("\nVerification completed!")
    _log("Report:", report_path)
