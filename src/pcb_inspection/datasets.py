"""PCB inspection datasets workflows."""

from pathlib import Path

from .logging_utils import log as _log


def prepare_visa(root: Path) -> None:
    """Run the prepare visa workflow under root."""
    import csv
    import random
    import shutil
    from collections import Counter, defaultdict

    import numpy as np
    from PIL import Image

    from .splits import check_source_splits

    # 1. 路径配置

    EXTRACT_DIR = root / "datasets" / "raw" / "VisA"

    SPLIT_CSV = root / "visa_source" / "spot-diff" / "split_csv" / "2cls_highshot.csv"

    OUTPUT = root / "datasets" / "visa_pcb"

    PCB_CLASSES = {"pcb1", "pcb2", "pcb3", "pcb4"}

    SEED = 42
    VAL_RATIO = 0.10

    # 自动寻找包含 pcb1/pcb2/pcb3/pcb4 的数据根目录
    candidates = [EXTRACT_DIR]

    if EXTRACT_DIR.exists():
        candidates.extend(p for p in EXTRACT_DIR.iterdir() if p.is_dir())

    RAW_ROOT = None

    for candidate in candidates:
        if all((candidate / name / "image_anno.csv").exists() for name in PCB_CLASSES):
            RAW_ROOT = candidate
            break

    if RAW_ROOT is None:
        raise FileNotFoundError(
            "Cannot find VisA root containing pcb1-pcb4. Please check extraction directory."
        )

    if not SPLIT_CSV.exists():
        raise FileNotFoundError(f"Missing official split CSV: {SPLIT_CSV}")

    # 2. 创建输出目录

    for split in ["train", "val", "test"]:
        (OUTPUT / "images" / split).mkdir(parents=True, exist_ok=True)

        (OUTPUT / "masks" / split).mkdir(parents=True, exist_ok=True)

    # 3. 读取官方划分文件

    records = []

    with open(SPLIT_CSV, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)

        header = next(reader)

        _log("CSV header:", header)

        for row in reader:
            if not row or len(row) < 5:
                continue

            obj, split, label, image_path, mask_path = row[:5]

            obj = obj.strip().lower()
            split = split.strip().lower()
            label = label.strip().lower()

            if obj not in PCB_CLASSES:
                continue

            if split not in {"train", "test"}:
                continue

            if label not in {"normal", "anomaly"}:
                continue

            records.append(
                {
                    "object": obj,
                    "official_split": split,
                    "label": label,
                    "image_path": image_path.strip(),
                    "mask_path": mask_path.strip(),
                }
            )

    _log("\nOfficial PCB records:", len(records))

    # 4. 从官方训练集划出验证集

    rng = random.Random(SEED)

    groups = defaultdict(list)
    official_test = []

    for record in records:
        if record["official_split"] == "test":
            official_test.append(record)

        else:
            key = (record["object"], record["label"])

            groups[key].append(record)

    train_records = []
    val_records = []

    for key, group in groups.items():
        rng.shuffle(group)

        if len(group) < 2:
            raise ValueError(f"Not enough training samples in group: {key}")

        val_count = max(1, round(len(group) * VAL_RATIO))

        val_records.extend(group[:val_count])
        train_records.extend(group[val_count:])

    _log("Train:", len(train_records))
    _log("Val:", len(val_records))
    _log("Test:", len(official_test))

    # 5. 转换图片和掩码

    def process_record(record, target_split):

        image_rel = record["image_path"].replace("\\", "/")
        mask_rel = record["mask_path"].replace("\\", "/")

        image_src = RAW_ROOT / image_rel

        if not image_src.exists():
            raise FileNotFoundError(image_src)

        with Image.open(image_src) as img:
            image = img.convert("RGB")

        width, height = image.size

        image_name = f"{record['object']}_{image_src.stem}{image_src.suffix.lower()}"

        mask_name = f"{record['object']}_{image_src.stem}.png"

        image_dst = OUTPUT / "images" / target_split / image_name
        mask_dst = OUTPUT / "masks" / target_split / mask_name

        if record["label"] == "normal":
            # 正常图片：全零掩码
            mask_array = np.zeros((height, width), dtype=np.uint8)

        else:
            if not mask_rel:
                raise ValueError(f"Missing anomaly mask: {record}")

            mask_src = RAW_ROOT / mask_rel

            if not mask_src.exists():
                raise FileNotFoundError(mask_src)

            with Image.open(mask_src) as m:
                original_mask = np.asarray(m)

            # 所有非零缺陷像素统一为类别 1
            if original_mask.ndim == 3:
                defect = np.any(original_mask != 0, axis=2)
            else:
                defect = original_mask != 0

            mask_array = defect.astype(np.uint8)

        if mask_array.shape != (height, width):
            raise ValueError(f"Image/mask shape mismatch: {image_src}")

        # 保存原始图像
        shutil.copy2(image_src, image_dst)

        # 保存单通道 PNG 类别掩码
        Image.fromarray(mask_array).save(mask_dst)

        return int(mask_array.sum())

    # 6. 执行转换

    statistics = Counter()

    check_source_splits(
        {
            split: [RAW_ROOT / record["image_path"].replace(chr(92), "/") for record in group]
            for split, group in (
                ("train", train_records),
                ("val", val_records),
                ("test", official_test),
            )
        }
    )

    for split, group in [("train", train_records), ("val", val_records), ("test", official_test)]:
        _log(f"\nProcessing {split}...")

        for record in group:
            defect_pixels = process_record(record, split)

            statistics[f"{split}_images"] += 1

            if record["label"] == "anomaly":
                statistics[f"{split}_anomaly"] += 1

            else:
                statistics[f"{split}_normal"] += 1

            statistics[f"{split}_defect_pixels"] += defect_pixels

    # 7. 生成 YAML

    yaml_content = f"""
    path: {OUTPUT.as_posix()}

    train: images/train
    val: images/val
    test: images/test

    masks_dir: masks

    names:
      0: background
      1: defect
    """

    yaml_path = OUTPUT / "visa_pcb.yaml"

    yaml_path.write_text(yaml_content.strip() + "\n", encoding="utf-8")

    # 8. 输出报告

    _log("\n========== DATASET SUMMARY ==========")

    for key, value in sorted(statistics.items()):
        _log(f"{key}: {value}")

    _log("\nDataset YAML:", yaml_path)

    _log("\nDataset preparation completed.")


def prepare_balanced(root: Path) -> None:
    """Run the prepare balanced workflow under root."""
    import random
    import shutil
    from collections import defaultdict

    import numpy as np
    from PIL import Image

    from .masks import read_mask

    SRC = root / "datasets" / "visa_pcb"

    DST = root / "datasets" / "visa_pcb_balanced"

    rng = random.Random(42)

    # 防止重复运行后混入旧样本
    if DST.exists():
        raise FileExistsError(f"Output directory already exists: {DST}")

    normal = defaultdict(list)
    anomaly = defaultdict(list)

    # 1. 根据掩码识别正常与缺陷样本

    mask_dir = SRC / "masks" / "train"

    for mask_path in sorted(mask_dir.glob("*.png")):
        mask = read_mask(mask_path)

        pcb_type = mask_path.stem.split("_")[0]

        if not set(np.unique(mask)).issubset({0, 1}):
            raise ValueError(f"Invalid mask: {mask_path}")

        if np.any(mask == 1):
            anomaly[pcb_type].append(mask_path)
        else:
            normal[pcb_type].append(mask_path)

    # 2. 每种PCB分别进行1:1采样

    selected = []

    _log("\n===== BALANCED DATASET =====")

    for pcb_type in sorted(anomaly):
        abnormal_items = anomaly[pcb_type]
        normal_items = normal[pcb_type]

        count = len(abnormal_items)

        if len(normal_items) < count:
            raise ValueError(f"Not enough normal images: {pcb_type}")

        sampled_normal = rng.sample(normal_items, count)

        selected.extend(abnormal_items)
        selected.extend(sampled_normal)

        _log(pcb_type, "| normal:", len(sampled_normal), "| anomaly:", len(abnormal_items))

    # 3. 创建目标目录

    for split in ["train", "val", "test"]:
        (DST / "images" / split).mkdir(parents=True, exist_ok=True)

        (DST / "masks" / split).mkdir(parents=True, exist_ok=True)

    # 4. 复制平衡训练集

    image_index = {}

    for p in (SRC / "images" / "train").iterdir():
        if not p.is_file():
            continue

        if p.stem in image_index:
            raise ValueError(f"Duplicate image: {p.stem}")

        image_index[p.stem] = p

    for mask_path in selected:
        image_path = image_index.get(mask_path.stem)

        if image_path is None:
            raise FileNotFoundError(mask_path.stem)

        with Image.open(image_path) as img, Image.open(mask_path) as mask:
            if img.size != mask.size:
                raise ValueError(f"Size mismatch: {image_path}")

        shutil.copy2(image_path, DST / "images" / "train" / image_path.name)

        shutil.copy2(mask_path, DST / "masks" / "train" / mask_path.name)

    # 5. 保留原始验证集与测试集

    for split in ["val", "test"]:
        for folder in ["images", "masks"]:
            shutil.copytree(SRC / folder / split, DST / folder / split, dirs_exist_ok=True)

    # 6. 生成 YAML

    yaml_text = f"""
    path: {DST.as_posix()}

    train: images/train
    val: images/val
    test: images/test

    masks_dir: masks

    names:
      0: background
      1: defect
    """

    yaml_path = DST / "visa_pcb_balanced.yaml"

    yaml_path.write_text(yaml_text.strip() + "\n", encoding="utf-8")

    _log("\n===== SUMMARY =====")

    _log("Train images:", len(selected))
    _log("Normal images:", len(selected) // 2)
    _log("Anomaly images:", len(selected) // 2)

    _log("YAML:", yaml_path)

    _log("Balanced dataset completed!")
