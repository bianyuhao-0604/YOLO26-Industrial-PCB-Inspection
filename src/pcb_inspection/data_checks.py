"""PCB inspection data checks workflows."""

from pathlib import Path

from .logging_utils import log as _log


def check_masks(root: Path) -> None:
    """Run the check masks workflow under root."""
    import numpy as np
    from PIL import Image

    ROOT = root / "datasets" / "visa_pcb"

    for split in ["train", "val", "test"]:
        image_dir = ROOT / "images" / split
        mask_dir = ROOT / "masks" / split

        masks = list(mask_dir.glob("*.png"))

        total = 0
        normal = 0
        anomaly = 0
        defect_pixels = 0
        invalid = []

        for mask_path in masks:
            mask = np.array(Image.open(mask_path).convert("L"))

            values = set(np.unique(mask).tolist())

            if not values.issubset({0, 1}):
                invalid.append((mask_path.name, values))

            pixels = int(np.count_nonzero(mask == 1))

            total += 1
            defect_pixels += pixels

            if pixels == 0:
                normal += 1
            else:
                anomaly += 1

        _log("\n==========", split, "==========")

        _log("Images:", len(list(image_dir.iterdir())))
        _log("Masks:", total)
        _log("Normal masks:", normal)
        _log("Anomaly masks:", anomaly)
        _log("Defect pixels:", defect_pixels)
        _log("Invalid masks:", len(invalid))

        if invalid:
            _log("Invalid examples:", invalid[:5])


def preview_patches(root: Path) -> None:
    """Run the preview patches workflow under root."""
    import random

    import cv2
    import numpy as np

    ROOT = root / "datasets" / "visa_pcb_patch640"

    OUTPUT = root / "diagnostics" / "patch_preview"

    OUTPUT.mkdir(parents=True, exist_ok=True)

    rng = random.Random(42)

    positive_masks = []

    for mask_path in sorted((ROOT / "masks" / "train").glob("*.png")):
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        assert mask is not None
        assert mask.shape == (640, 640)
        assert set(np.unique(mask)).issubset({0, 1})

        if np.any(mask == 1):
            positive_masks.append(mask_path)

    samples = rng.sample(positive_masks, min(12, len(positive_masks)))

    for mask_path in samples:
        image_path = ROOT / "images" / "train" / mask_path.name

        image = cv2.imread(str(image_path))

        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        assert image is not None
        assert image.shape[:2] == mask.shape

        # 缺陷区域显示为红色
        overlay = image.copy()

        overlay[mask == 1] = (0, 0, 255)

        blended = cv2.addWeighted(image, 0.6, overlay, 0.4, 0)

        mask_view = cv2.cvtColor(mask * 255, cv2.COLOR_GRAY2BGR)

        panel = np.hstack([image, mask_view, blended])

        cv2.imwrite(str(OUTPUT / mask_path.name), panel)

    _log("Positive patches:", len(positive_masks))
    _log("Preview directory:", OUTPUT)
    _log("Patch inspection completed!")


def check_resolution(root: Path) -> None:
    """Run the check resolution workflow under root."""
    from collections import Counter, defaultdict

    import numpy as np
    from PIL import Image

    ROOT = root / "datasets" / "visa_pcb"

    image_sizes = defaultdict(Counter)
    defect_sizes = defaultdict(list)

    IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}

    for split in ["train", "val", "test"]:
        image_dir = ROOT / "images" / split
        mask_dir = ROOT / "masks" / split

        for image_path in sorted(image_dir.iterdir()):
            if image_path.suffix.lower() not in IMAGE_SUFFIXES:
                continue

            pcb_type = image_path.stem.split("_")[0]

            mask_path = mask_dir / f"{image_path.stem}.png"

            with Image.open(image_path) as img:
                width, height = img.size

            image_sizes[pcb_type][(width, height)] += 1

            with Image.open(mask_path) as m:
                mask = np.array(m)

            if mask.shape != (height, width):
                raise ValueError(f"Shape mismatch: {image_path}")

            ys, xs = np.where(mask == 1)

            if len(xs) == 0:
                continue

            bbox_width = int(xs.max() - xs.min() + 1)
            bbox_height = int(ys.max() - ys.min() + 1)

            defect_sizes[pcb_type].append(
                [len(xs), bbox_width, bbox_height, len(xs) / (width * height)]
            )

    _log("\n========== IMAGE RESOLUTION ==========")

    for pcb_type in sorted(image_sizes):
        _log(f"\n{pcb_type}")

        for size, count in image_sizes[pcb_type].most_common(10):
            _log(f"Resolution: {size[0]} x {size[1]}", f"| Count: {count}")

    _log("\n========== DEFECT STATISTICS ==========")

    for pcb_type in sorted(defect_sizes):
        arr = np.asarray(defect_sizes[pcb_type])

        _log(f"\n{pcb_type}")

        _log("Anomaly images:", len(arr))

        _log("Defect pixel percentiles P10/P50/P90:", np.percentile(arr[:, 0], [10, 50, 90]))

        _log("BBox width P10/P50/P90:", np.percentile(arr[:, 1], [10, 50, 90]))

        _log("BBox height P10/P50/P90:", np.percentile(arr[:, 2], [10, 50, 90]))

        _log("Defect ratio P10/P50/P90 (%):", np.percentile(arr[:, 3] * 100, [10, 50, 90]))

    _log("\nResolution analysis completed.")
