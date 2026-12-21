"""PCB inspection patch dataset workflows."""

from pathlib import Path

from .logging_utils import log as _log


def prepare_patches(root: Path) -> None:
    """Run the prepare patches workflow under root."""
    import csv
    import random
    from collections import Counter, defaultdict

    import numpy as np
    from PIL import Image

    from .masks import read_mask
    from .splits import check_source_splits, image_paths
    from .tiling import PATCH_SIZE, STRIDE, get_positions

    SRC = root / "datasets" / "visa_pcb_balanced"
    DST = root / "datasets" / "visa_pcb_patch640"

    SEED = 42

    rng = random.Random(SEED)

    if DST.exists():
        raise FileExistsError(f"Output directory already exists: {DST}")

    # 1. 计算滑动窗口位置

    check_source_splits(
        {split: image_paths(SRC / "images" / split) for split in ("train", "val", "test")}
    )

    # 2. 创建目录

    for split in ["train", "val"]:
        for folder in ["images", "masks"]:
            (DST / folder / split).mkdir(parents=True, exist_ok=True)

    # 3. 扫描 Patch 候选区域

    def collect_patches(split):

        records = []

        image_dir = SRC / "images" / split
        mask_dir = SRC / "masks" / split

        for image_path in sorted(image_dir.iterdir()):
            if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
                continue

            mask_path = mask_dir / f"{image_path.stem}.png"

            with Image.open(image_path) as img:
                width, height = img.size

            mask = read_mask(mask_path)

            if mask.shape != (height, width):
                raise ValueError(f"Shape mismatch: {image_path}")

            if not set(np.unique(mask)).issubset({0, 1}):
                raise ValueError(f"Invalid mask values: {mask_path}")

            pcb_type = image_path.stem.split("_")[0]

            xs = get_positions(width)
            ys = get_positions(height)

            for y in ys:
                for x in xs:
                    patch_mask = mask[y : y + PATCH_SIZE, x : x + PATCH_SIZE]

                    defect_pixels = int(np.count_nonzero(patch_mask == 1))

                    records.append(
                        {
                            "split": split,
                            "pcb": pcb_type,
                            "image_path": image_path,
                            "mask_path": mask_path,
                            "x": x,
                            "y": y,
                            "defect_pixels": defect_pixels,
                            "positive": defect_pixels > 0,
                        }
                    )

        return records

    # 4. 平衡训练 Patch

    train_candidates = collect_patches("train")
    val_records = collect_patches("val")

    positive = defaultdict(list)
    negative = defaultdict(list)

    for record in train_candidates:
        pcb_type = record["pcb"]

        if record["positive"]:
            positive[pcb_type].append(record)
        else:
            negative[pcb_type].append(record)

    train_records = []

    _log("\n===== TRAIN PATCH SAMPLING =====")

    for pcb_type in sorted(positive):
        pos = positive[pcb_type]
        neg = negative[pcb_type]

        count = len(pos)

        if len(neg) < count:
            raise RuntimeError(f"Not enough negative patches: {pcb_type}")

        sampled_neg = rng.sample(neg, count)

        train_records.extend(pos)
        train_records.extend(sampled_neg)

        _log(pcb_type, "| Positive:", len(pos), "| Negative:", len(sampled_neg))

    # 5. 保存 Patch

    def save_patches(records):

        stats = Counter()
        manifest = []

        # 同一张原图连续处理，减少重复读取
        records = sorted(records, key=lambda r: str(r["image_path"]))

        current_path = None
        image = None
        mask = None

        for r in records:
            image_path = r["image_path"]
            mask_path = r["mask_path"]

            if image_path != current_path:
                with Image.open(image_path) as img:
                    image = np.array(img.convert("RGB"))

                mask = read_mask(mask_path)

                current_path = image_path

            x = r["x"]
            y = r["y"]
            split = r["split"]

            image_patch = image[y : y + PATCH_SIZE, x : x + PATCH_SIZE]

            mask_patch = mask[y : y + PATCH_SIZE, x : x + PATCH_SIZE]

            name = f"{image_path.stem}_x{x:04d}_y{y:04d}"

            # PNG 无损保存，避免额外 JPEG 压缩
            Image.fromarray(image_patch).save(DST / "images" / split / f"{name}.png")

            Image.fromarray(mask_patch.astype(np.uint8)).save(DST / "masks" / split / f"{name}.png")

            stats[f"{split}_total"] += 1

            if r["positive"]:
                stats[f"{split}_positive"] += 1
            else:
                stats[f"{split}_negative"] += 1

            manifest.append(
                {
                    "split": split,
                    "patch_name": name,
                    "source_image": image_path.name,
                    "pcb": r["pcb"],
                    "x": x,
                    "y": y,
                    "defect_pixels": r["defect_pixels"],
                    "positive": int(r["positive"]),
                }
            )

        return stats, manifest

    train_stats, train_manifest = save_patches(train_records)

    # 验证集保留全部 Patch，不做平衡采样
    val_stats, val_manifest = save_patches(val_records)

    # 6. 保存裁剪坐标记录

    manifest_path = DST / "patch_manifest.csv"

    all_manifest = train_manifest + val_manifest

    with open(manifest_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_manifest[0].keys()))

        writer.writeheader()
        writer.writerows(all_manifest)

    # 7. 生成数据集 YAML

    yaml_path = DST / "visa_pcb_patch640.yaml"

    yaml_path.write_text(
        f"""
    path: {DST.as_posix()}

    train: images/train
    val: images/val

    masks_dir: masks

    names:
      0: background
      1: defect
    """.strip()
        + "\n",
        encoding="utf-8",
    )

    # 8. 输出统计

    _log("\n===== PATCH DATASET SUMMARY =====")

    _log("Train candidates:", len(train_candidates))

    for key, value in sorted((train_stats + val_stats).items()):
        _log(f"{key}: {value}")

    _log("Patch size:", PATCH_SIZE)
    _log("Stride:", STRIDE)
    _log("YAML:", yaml_path)
    _log("Manifest:", manifest_path)

    _log("\nPatch dataset preparation completed!")
