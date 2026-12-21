"""PCB inspection training workflows."""

from pathlib import Path

from .experiment_config import load_experiment
from .logging_utils import log as _log


def train(root: Path, *, config: Path, device: int | str = 0, show_config: bool = False) -> None:
    """Train one historical configuration with an explicit runtime device."""
    settings = load_experiment(config)
    weights = root / settings["initial_weights"]
    data = root / settings["dataset_yaml"]
    if show_config:
        import json

        print(
            json.dumps(
                {
                    **settings,
                    "initial_weights": str(weights),
                    "dataset_yaml": str(data),
                    "project": str(root / "runs"),
                    "device": device,
                },
                indent=2,
            )
        )
        return

    from ultralytics import YOLO

    for path in (weights, data):
        if not path.is_file():
            raise FileNotFoundError(path)
    result = YOLO(str(weights)).train(
        data=str(data),
        project=str(root / "runs"),
        name=settings["run_name"],
        device=device,
        **settings["train"],
    )
    _log(result.results_dict)


def validate_baseline(root: Path, *, device: int | str = 0) -> None:
    """Run the validate baseline workflow under root."""
    from ultralytics import YOLO

    # 加载训练完成的最佳权重
    model_path = root / "runs" / "YOLO26n_VisA_PCB" / "weights" / "best.pt"

    # VisA 数据集配置
    data_path = root / "datasets" / "visa_pcb" / "visa_pcb.yaml"

    _log("Loading model...")

    model = YOLO(str(model_path))

    _log("Starting validation...")

    metrics = model.val(
        data=str(data_path),
        split="test",
        imgsz=640,
        batch=2,
        device=device,
        workers=0,  # 关键：关闭多进程加载
        plots=True,
        project=str(root / "runs"),
        name="visa_pcb_validation",
        exist_ok=True,
    )

    _log("\n========== VALIDATION RESULTS ==========")

    _log("Results:", metrics.results_dict)

    _log("\nValidation completed successfully!")


def validate_balanced(root: Path, *, device: int | str = 0) -> None:
    """Run the validate balanced workflow under root."""
    from ultralytics import YOLO

    MODEL_PATH = root / "runs" / "YOLO26n_VisA_PCB_Balanced" / "weights" / "best.pt"

    DATA_PATH = root / "datasets" / "visa_pcb_balanced" / "visa_pcb_balanced.yaml"

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(MODEL_PATH)
    if not DATA_PATH.is_file():
        raise FileNotFoundError(DATA_PATH)

    model = YOLO(str(MODEL_PATH))

    # 使用独立测试集评估
    metrics = model.val(
        data=str(DATA_PATH),
        split="test",
        imgsz=1024,
        batch=2,
        device=device,
        workers=0,
        plots=True,
        project=str(root / "runs"),
        name="YOLO26n_VisA_PCB_Balanced_Test",
    )

    _log("\n========== FINAL TEST RESULTS ==========")

    _log(metrics.results_dict)

    _log("\nTest completed!")


def overfit(root: Path, *, device: int | str = 0) -> None:
    """Run the overfit workflow under root."""
    import shutil

    import numpy as np
    from PIL import Image
    from ultralytics import YOLO

    SRC = root / "datasets" / "visa_pcb"

    DST = root / "datasets" / "visa_overfit"

    for folder in ["images", "masks"]:
        (DST / folder / "train").mkdir(parents=True, exist_ok=True)

    count = 0

    image_index = {p.stem: p for p in (SRC / "images" / "train").iterdir() if p.is_file()}

    for mask_path in sorted((SRC / "masks" / "train").glob("*.png")):
        mask = np.asarray(Image.open(mask_path))

        # 选择缺陷面积相对较大的8张图片
        if np.count_nonzero(mask == 1) < 3000:
            continue

        image_path = image_index[mask_path.stem]

        shutil.copy2(image_path, DST / "images" / "train" / image_path.name)

        shutil.copy2(mask_path, DST / "masks" / "train" / mask_path.name)

        count += 1

        if count == 8:
            break

    if count != 8:
        raise RuntimeError("Insufficient defect samples")

    yaml_path = DST / "overfit.yaml"

    yaml_path.write_text(
        f"""
    path: {DST.as_posix()}
    train: images/train
    val: images/train
    masks_dir: masks

    names:
      0: background
      1: defect
    """.strip(),
        encoding="utf-8",
    )

    model = YOLO(str(root / "weights" / "yolo26n-sem-ade20k.pt"))

    model.train(
        data=str(yaml_path),
        epochs=100,
        imgsz=1024,
        batch=2,
        device=device,
        workers=0,
        optimizer="AdamW",
        lr0=0.001,
        patience=0,
        mosaic=0.0,
        mixup=0.0,
        degrees=0.0,
        translate=0.0,
        scale=0.0,
        fliplr=0.0,
        flipud=0.0,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.0,
        project=str(root / "runs"),
        name="visa_overfit_test",
        plots=True,
    )
