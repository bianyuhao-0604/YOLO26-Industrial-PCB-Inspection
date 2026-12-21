"""YOLO semantic prediction and sliding-window inference."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from .masks import validate_mask
from .tiling import PATCH_SIZE, coordinates, fuse_votes, threshold_votes


def get_semantic_mask(result: Any, expected_shape: tuple[int, int]) -> np.ndarray:
    """Extract Ultralytics' restored semantic class map."""
    if result.semantic_mask is None:
        raise RuntimeError("Model returned no semantic mask")
    data = result.semantic_mask.data
    if hasattr(data, "cpu"):
        data = data.cpu().numpy()
    mask = validate_mask(np.asarray(data).squeeze(), shape=expected_shape)
    return mask.astype(np.uint8)


def predict_full(model: Any, image: np.ndarray, device: int | str) -> np.ndarray:
    """Run the historical Full1024 path; preprocessing belongs to YOLO."""
    result = model.predict(source=image, imgsz=1024, device=device, verbose=False)[0]
    return get_semantic_mask(result, image.shape[:2])


def predict_patch(model: Any, image: np.ndarray, device: int | str, batch: int = 2) -> np.ndarray:
    """Run Patch640 without bypassing YOLO preprocessing or mask restoration."""
    shape = image.shape[:2]
    coords = coordinates(*shape)

    def votes() -> Iterator[tuple[int, int, np.ndarray]]:
        for start in range(0, len(coords), batch):
            chunk = coords[start : start + batch]
            patches = [
                np.ascontiguousarray(image[y : y + PATCH_SIZE, x : x + PATCH_SIZE])
                for x, y in chunk
            ]
            results = model.predict(
                source=patches,
                imgsz=PATCH_SIZE,
                batch=batch,
                device=device,
                verbose=False,
            )
            if len(results) != len(chunk):
                raise RuntimeError("Prediction count mismatch")
            for (x, y), result in zip(chunk, results):
                yield x, y, get_semantic_mask(result, (PATCH_SIZE, PATCH_SIZE))

    return fuse_votes(shape, votes())


def predict_image(
    model_path: Path,
    image_path: Path,
    output: Path,
    *,
    mode: str = "patch640",
    device: int | str = 0,
    threshold: float = 0.5,
) -> None:
    """Save a 0/1 PNG using the shared full-image or Patch640 model path."""
    import cv2
    from ultralytics import YOLO

    if output.suffix.lower() != ".png" or not 0.0 <= threshold <= 1.0:
        raise ValueError("Use a PNG output and a vote threshold between 0 and 1")
    if mode not in {"full", "patch640"}:
        raise ValueError(f"Unsupported inference mode: {mode}")
    for path in (model_path, image_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    if output.resolve() in {image_path.resolve(), model_path.resolve()}:
        raise ValueError("The output must differ from the image and model paths")
    image = read_bgr(image_path)
    model = YOLO(str(model_path), task="semantic")
    if mode == "patch640":
        mask = threshold_votes(predict_patch(model, image, device), threshold)
    else:
        mask = predict_full(model, image, device)
    output.parent.mkdir(parents=True, exist_ok=True)
    success, encoded = cv2.imencode(".png", mask)
    if not success:
        raise OSError(f"Cannot encode mask: {output}")
    output.write_bytes(encoded.tobytes())


def read_bgr(path: Path) -> np.ndarray:
    """Decode an image to the BGR uint8 layout expected by Ultralytics."""
    import cv2

    image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    return image
