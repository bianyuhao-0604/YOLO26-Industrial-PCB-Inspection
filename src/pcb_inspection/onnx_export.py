"""PCB inspection onnx export workflows."""

from pathlib import Path

from .logging_utils import log as _log


def export_patch640(root: Path, *, device: int | str = 0) -> None:
    """Run the export patch640 workflow under root."""
    import hashlib
    import shutil

    import onnx
    from ultralytics import YOLO

    from .onnx_contract import check_contract

    MODEL_PATH = root / "deployment" / "models" / "yolo26n_visa_pcb_patch640.pt"

    OUTPUT_DIR = root / "deployment" / "models"

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(MODEL_PATH)

    # 1. 加载 PyTorch 模型

    _log("Loading YOLO26n-sem...")

    model = YOLO(str(MODEL_PATH))

    # 2. 导出 ONNX

    _log("\nExporting FP32 ONNX...")

    exported_path = model.export(
        format="onnx", imgsz=640, batch=1, dynamic=False, simplify=True, half=False, device=device
    )

    exported_path = Path(exported_path)

    if not exported_path.exists():
        raise FileNotFoundError(exported_path)

    # 3. 复制到部署目录

    final_path = OUTPUT_DIR / "yolo26n_visa_pcb_patch640.onnx"

    if exported_path.resolve() != final_path.resolve():
        shutil.copy2(exported_path, final_path)

    # 4. 检查 ONNX

    _log("\nChecking ONNX model...")

    onnx_model = onnx.load(str(final_path))

    check_contract(final_path)

    _log("ONNX check passed!")

    # 5. 输出模型信息

    def sha256(path):

        h = hashlib.sha256()

        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)

        return h.hexdigest()

    _log("\n========== EXPORT RESULTS ==========")

    _log("PT:", MODEL_PATH)
    _log("ONNX:", final_path)

    _log("PT size:", round(MODEL_PATH.stat().st_size / 1024 / 1024, 2), "MB")

    _log("ONNX size:", round(final_path.stat().st_size / 1024 / 1024, 2), "MB")

    _log("SHA256:", sha256(final_path))

    _log("\nONNX INPUTS:")

    for item in onnx_model.graph.input:
        _log(item.name)

    _log("\nONNX OUTPUTS:")

    for item in onnx_model.graph.output:
        _log(item.name)

    _log("\nONNX export completed!")
