"""PCB inspection evaluation workflows."""

from pathlib import Path

from .logging_utils import log as _log


def evaluate_patch640(root: Path, *, device: int | str = 0) -> None:
    """Run the evaluate patch640 workflow under root."""
    import csv
    import time
    from collections import defaultdict

    import cv2
    import numpy as np
    from ultralytics import YOLO

    from .inference import predict_full, predict_patch
    from .metrics import calculate_confusion, calculate_metrics

    # 1. 项目配置

    # 使用原始完整图像验证集
    ROOT = root / "datasets" / "visa_pcb"

    SPLIT = "val"

    MODEL_FULL = root / "runs" / "YOLO26n_VisA_PCB_Weighted_10" / "weights" / "best.pt"

    MODEL_PATCH = root / "runs" / "YOLO26n_VisA_PCB_Patch640" / "weights" / "best.pt"

    BATCH = 2

    OUTPUT = root / "runs" / "visa_patch_comparison"

    OUTPUT.mkdir(parents=True, exist_ok=True)

    # 检查路径
    for path in [MODEL_FULL, MODEL_PATCH, ROOT / "images" / SPLIT, ROOT / "masks" / SPLIT]:
        if not path.exists():
            raise FileNotFoundError(path)

    # 2. 加载模型

    _log("\n========== LOADING MODELS ==========")

    full_model = YOLO(str(MODEL_FULL))
    patch_model = YOLO(str(MODEL_PATCH))

    _log("Full model:", MODEL_FULL)
    _log("Patch model:", MODEL_PATCH)

    # 3. 滑动窗口坐标

    # 4. 提取语义分割掩码

    # 5. Hann 窗口权重

    # 避免边缘权重为0

    # 6. E05 整图推理

    # 7. E06 Patch 滑动窗口推理

    # 8. 计算混淆矩阵

    # 9. 计算评价指标

    # 10. 读取验证集

    IMAGE_DIR = ROOT / "images" / SPLIT
    MASK_DIR = ROOT / "masks" / SPLIT

    images = sorted(
        p for p in IMAGE_DIR.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    )

    if not images:
        raise RuntimeError("No validation images found")

    _log("\n========== DATASET ==========")
    _log("Validation images:", len(images))

    # 11. 预热 GPU

    _log("\n========== GPU WARMUP ==========")

    warmup_image = cv2.imread(str(images[0]))

    if warmup_image is None:
        raise RuntimeError("Cannot read warmup image")

    predict_full(full_model, warmup_image, device)
    predict_patch(patch_model, warmup_image, device, BATCH)

    _log("Warmup completed")

    # 12. 正式评估

    total_full = np.zeros(4, dtype=np.int64)

    total_patch = np.zeros(4, dtype=np.int64)

    pcb_stats = defaultdict(
        lambda: {"full": np.zeros(4, dtype=np.int64), "patch": np.zeros(4, dtype=np.int64)}
    )

    time_full = []
    time_patch = []

    per_image_rows = []

    PRED_FULL_DIR = OUTPUT / "predictions_full"
    PRED_PATCH_DIR = OUTPUT / "predictions_patch"
    PRED_SCORE_DIR = OUTPUT / "patch_scores"

    PRED_FULL_DIR.mkdir(exist_ok=True)
    PRED_PATCH_DIR.mkdir(exist_ok=True)
    PRED_SCORE_DIR.mkdir(exist_ok=True)

    for index, image_path in enumerate(images, start=1):
        image = cv2.imread(str(image_path))

        mask_path = MASK_DIR / f"{image_path.stem}.png"

        gt = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        if image is None or gt is None:
            raise RuntimeError(f"Cannot read image or mask: {image_path}")

        h, w = image.shape[:2]

        if gt.shape != (h, w):
            raise ValueError(f"GT size mismatch: {image_path}")

        if not set(np.unique(gt)).issubset({0, 1}):
            raise ValueError(f"Invalid GT values: {np.unique(gt)}")

        # --------------------------
        # E05
        # --------------------------

        start = time.perf_counter()

        pred_full = predict_full(full_model, image, device)

        elapsed_full = (time.perf_counter() - start) * 1000

        # --------------------------
        # E06
        # --------------------------

        start = time.perf_counter()

        patch_score = predict_patch(patch_model, image, device, BATCH)

        # 保存原始融合分数
        np.save(PRED_SCORE_DIR / f"{image_path.stem}.npy", patch_score.astype(np.float32))
        # 当前基准阈值
        pred_patch = (patch_score >= 0.5).astype(np.uint8)

        elapsed_patch = (time.perf_counter() - start) * 1000

        # --------------------------
        # 混淆矩阵
        # --------------------------

        cm_full = calculate_confusion(gt, pred_full)

        cm_patch = calculate_confusion(gt, pred_patch)

        total_full += cm_full
        total_patch += cm_patch

        pcb_type = image_path.stem.split("_")[0]

        pcb_stats[pcb_type]["full"] += cm_full
        pcb_stats[pcb_type]["patch"] += cm_patch

        time_full.append(elapsed_full)
        time_patch.append(elapsed_patch)

        # 保存预测掩码，像素值为0/1
        cv2.imwrite(str(PRED_FULL_DIR / f"{image_path.stem}.png"), pred_full)

        cv2.imwrite(str(PRED_PATCH_DIR / f"{image_path.stem}.png"), pred_patch)

        for model_name, cm, elapsed in [
            ("Full1024", cm_full, elapsed_full),
            ("Patch640", cm_patch, elapsed_patch),
        ]:
            m = calculate_metrics(cm)

            per_image_rows.append(
                {
                    "Image": image_path.name,
                    "PCB": pcb_type,
                    "Model": model_name,
                    **m,
                    "Time_ms": elapsed,
                }
            )

        _log(
            f"[{index}/{len(images)}] "
            f"{image_path.name} "
            f"| Full={elapsed_full:.1f}ms "
            f"| Patch={elapsed_patch:.1f}ms"
        )

    # 13. 汇总总体指标

    summary_rows = []

    def print_result(name, cm, times):

        result = calculate_metrics(cm)

        result["Mean_Time_ms"] = float(np.mean(times))

        result["P95_Time_ms"] = float(np.percentile(times, 95))

        _log(f"\n========== {name} ==========")

        for key, value in result.items():
            if isinstance(value, float):
                _log(f"{key}: {value:.6f}")
            else:
                _log(f"{key}: {value}")

        summary_rows.append({"Group": "Overall", "Model": name, **result})

    print_result("Full1024", total_full, time_full)

    print_result("Patch640", total_patch, time_patch)

    # 14. PCB1～PCB4 分组评价

    _log("\n========== PCB TYPE RESULTS ==========")

    for pcb_type in sorted(pcb_stats):
        for model_name in ["full", "patch"]:
            cm = pcb_stats[pcb_type][model_name]

            result = calculate_metrics(cm)

            label = "Full1024" if model_name == "full" else "Patch640"

            _log(f"\n{pcb_type} | {label}")

            _log("Defect IoU:", round(result["Defect_IoU"], 4))

            _log("Precision:", round(result["Precision"], 4))

            _log("Recall:", round(result["Recall"], 4))

            summary_rows.append(
                {"Group": pcb_type, "Model": label, **result, "Mean_Time_ms": "", "P95_Time_ms": ""}
            )

    # 15. 保存 CSV

    summary_path = OUTPUT / "comparison_summary.csv"

    with open(summary_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))

        writer.writeheader()
        writer.writerows(summary_rows)

    detail_path = OUTPUT / "per_image_metrics.csv"

    with open(detail_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_image_rows[0].keys()))

        writer.writeheader()
        writer.writerows(per_image_rows)

    # 16. 完成

    _log("\n===================================")
    _log("PATCH COMPARISON COMPLETED")
    _log("===================================")

    _log("Summary:", summary_path)
    _log("Per-image:", detail_path)

    _log("Full masks:", PRED_FULL_DIR)
    _log("Patch masks:", PRED_PATCH_DIR)


def sweep_thresholds(root: Path) -> None:
    """Run the sweep thresholds workflow under root."""
    import csv
    from collections import defaultdict

    import cv2
    import numpy as np

    from .metrics import calculate_confusion as confusion
    from .metrics import calculate_metrics

    ROOT = root / "datasets" / "visa_pcb"

    MASK_DIR = ROOT / "masks" / "val"

    SCORE_DIR = root / "runs" / "visa_patch_comparison" / "patch_scores"

    OUTPUT = root / "runs" / "visa_patch_comparison" / "threshold_search"

    OUTPUT.mkdir(parents=True, exist_ok=True)

    THRESHOLDS = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]

    # 1. 混淆矩阵

    # 2. 计算指标

    # 3. 检查数据

    score_files = sorted(SCORE_DIR.glob("*.npy"))

    if not score_files:
        raise FileNotFoundError(f"No score files found: {SCORE_DIR}")

    _log("Score files:", len(score_files))

    # 4. 遍历阈值

    overall_rows = []
    pcb_rows = []

    for threshold in THRESHOLDS:
        total_cm = np.zeros(4, dtype=np.int64)

        pcb_cm = defaultdict(lambda: np.zeros(4, dtype=np.int64))

        for score_path in score_files:
            stem = score_path.stem

            mask_path = MASK_DIR / f"{stem}.png"

            if not mask_path.exists():
                raise FileNotFoundError(mask_path)

            score = np.load(score_path, allow_pickle=False)

            gt = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

            if gt is None:
                raise RuntimeError(mask_path)

            if score.shape != gt.shape:
                raise ValueError(f"Shape mismatch: {stem}")

            if not np.isfinite(score).all():
                raise ValueError(f"Invalid scores: {stem}")

            if score.min() < 0 or score.max() > 1:
                raise ValueError(f"Score outside [0,1]: {stem}")

            if not set(np.unique(gt)).issubset({0, 1}):
                raise ValueError(f"Invalid GT mask: {stem}")

            pred = (score >= threshold).astype(np.uint8)

            cm = confusion(gt, pred)

            total_cm += cm

            pcb_type = stem.split("_")[0]

            pcb_cm[pcb_type] += cm

        # 总体指标
        metrics = calculate_metrics(total_cm)

        overall_rows.append({"Threshold": threshold, **metrics})

        _log(f"\n========== THRESHOLD {threshold:.2f} ==========")

        for key, value in metrics.items():
            if isinstance(value, float):
                _log(f"{key}: {value:.6f}")
            else:
                _log(f"{key}: {value}")

        # PCB 分组指标
        for pcb_type in sorted(pcb_cm):
            result = calculate_metrics(pcb_cm[pcb_type])

            pcb_rows.append({"Threshold": threshold, "PCB": pcb_type, **result})

    # 5. 保存结果

    def save_csv(path, rows):

        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))

            writer.writeheader()
            writer.writerows(rows)

    save_csv(OUTPUT / "threshold_overall.csv", overall_rows)

    save_csv(OUTPUT / "threshold_by_pcb.csv", pcb_rows)

    # 6. 输出推荐结果

    best = max(overall_rows, key=lambda x: x["Defect_IoU"])

    _log("\n================================")
    _log("THRESHOLD SEARCH COMPLETED")
    _log("================================")

    _log("Best IoU threshold:", best["Threshold"])

    _log("Best Defect IoU:", best["Defect_IoU"])

    _log("Recall:", best["Recall"])

    _log("Precision:", best["Precision"])

    _log("Results:", OUTPUT)


def diagnose_prediction(root: Path, *, device: int | str = 0) -> None:
    """Run the diagnose prediction workflow under root."""
    import cv2
    import numpy as np
    from PIL import Image
    from ultralytics import YOLO

    from .metrics import calculate_confusion

    MODEL_PATH = root / "runs" / "YOLO26n_VisA_PCB" / "weights" / "best.pt"

    IMAGE_DIR = root / "datasets/visa_pcb/images/test"
    MASK_DIR = root / "datasets/visa_pcb/masks/test"

    OUTPUT = root / "diagnostics"
    OUTPUT.mkdir(exist_ok=True)

    model = YOLO(str(MODEL_PATH))

    # 找出包含缺陷的测试图片
    anomaly_masks = []

    for mask_path in MASK_DIR.glob("*.png"):
        gt = np.array(Image.open(mask_path).convert("L"))

        if np.any(gt == 1):
            anomaly_masks.append(mask_path)

    _log("Anomaly images:", len(anomaly_masks))

    for mask_path in anomaly_masks[:5]:
        image_path = next((p for p in IMAGE_DIR.glob("*") if p.stem == mask_path.stem), None)

        if image_path is None:
            _log("Missing image:", mask_path.name)
            continue

        gt = np.array(Image.open(mask_path).convert("L"))

        result = model.predict(source=str(image_path), imgsz=640, device=device, verbose=False)[0]

        if result.semantic_mask is None:
            _log("No semantic mask:", image_path.name)
            continue

        pred = result.semantic_mask.data.cpu().numpy().squeeze()

        if pred.shape != gt.shape:
            pred = cv2.resize(
                pred.astype(np.uint8), (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST
            )

        gt_binary = gt == 1
        pred_binary = pred == 1

        tp, fp, fn, _ = calculate_confusion(gt_binary, pred_binary)

        _log("\n", image_path.name)
        _log("GT defect pixels:", int(gt_binary.sum()))
        _log("Pred defect pixels:", int(pred_binary.sum()))
        _log("TP:", int(tp), "FP:", int(fp), "FN:", int(fn))
        _log("Prediction classes:", np.unique(pred))

        Image.fromarray((gt_binary * 255).astype(np.uint8)).save(
            OUTPUT / f"{image_path.stem}_GT.png"
        )

        Image.fromarray((pred_binary * 255).astype(np.uint8)).save(
            OUTPUT / f"{image_path.stem}_Pred.png"
        )

    _log("\nDiagnosis completed.")
