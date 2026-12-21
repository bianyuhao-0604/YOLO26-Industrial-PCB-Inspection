"""PCB inspection models workflows."""

from pathlib import Path

from .logging_utils import log as _log


def download_model(root: Path) -> None:
    """Run the download model workflow under root."""
    from ultralytics import YOLO

    WEIGHTS_DIR = root / "weights"

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

    # 进入权重目录

    # ADE20K 预训练语义分割模型
    MODEL_NAME = "yolo26n-sem-ade20k.pt"

    _log("Downloading:", MODEL_NAME)

    model = YOLO(str(WEIGHTS_DIR / MODEL_NAME))

    _log("\n========== MODEL INFO ==========")
    _log("Task:", model.task)
    _log("Classes:", model.names)
    _log("Model exists:", (WEIGHTS_DIR / MODEL_NAME).exists())

    # 查看网络结构
    model.info(verbose=True)

    _log("\nModel download completed.")


def check_model(root: Path) -> None:
    """Run the check model workflow under root."""
    import torch
    from ultralytics import YOLO

    model = YOLO(root / "weights" / "yolo26n-sem-ade20k.pt")

    _log("Model task:", model.task)
    _log("CUDA:", torch.cuda.is_available())

    if torch.cuda.is_available():
        _log("GPU:", torch.cuda.get_device_name(0))

    model.info(verbose=True)

    _log("Model check completed.")
