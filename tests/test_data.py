"""CPU dataset preparation and source isolation tests."""

import numpy as np
import pytest
from PIL import Image

from pcb_inspection.masks import read_mask, validate_mask
from pcb_inspection.patch_dataset import prepare_patches
from pcb_inspection.splits import check_source_splits, image_paths


def save_pair(base, split, name, color):
    image = np.zeros((640, 1120, 3), dtype=np.uint8)
    image[..., 2] = color
    image[12:22, 20:30, 0] = 255
    mask = (image[..., 0] == 255).astype(np.uint8)
    for folder, array in (("images", image), ("masks", mask)):
        d = base / folder / split
        d.mkdir(parents=True, exist_ok=True)
        Image.fromarray(array).save(d / f"{name}.png")


def test_paired_tiles_and_paths(tmp_path):
    root = tmp_path / "PCB 样本 with spaces"
    base = root / "datasets/visa_pcb_balanced"
    for split, color in (("train", 100), ("val", 170), ("test", 200)):
        save_pair(base, split, "pcb1_001", color)
    prepare_patches(root)
    dst = root / "datasets/visa_pcb_patch640"
    for split in ("train", "val"):
        images = image_paths(dst / "images" / split)
        assert [p.stem for p in images] == ["pcb1_001_x0000_y0000", "pcb1_001_x0480_y0000"]
        for path in images:
            mask = read_mask(dst / "masks" / split / path.name)
            with Image.open(path) as im:
                np.testing.assert_array_equal(mask, np.asarray(im)[..., 0] == 255)


def test_missing_mask_fails(tmp_path):
    base = tmp_path / "datasets/visa_pcb_balanced"
    for split, color in (("train", 100), ("val", 170), ("test", 200)):
        save_pair(base, split, "pcb1_001", color)
    (base / "masks/train/pcb1_001.png").unlink()
    with pytest.raises(FileNotFoundError, match="pcb1_001.png"):
        prepare_patches(tmp_path)


@pytest.mark.parametrize("value", [-1, 2, 255, float("nan")])
def test_invalid_mask_values(value):
    with pytest.raises(ValueError, match="class IDs"):
        validate_mask(np.array([[0, value]]))


@pytest.mark.parametrize("a,b", [("train", "val"), ("train", "test"), ("val", "test")])
def test_all_split_pairs(tmp_path, a, b):
    first, alias = tmp_path / "a.png", tmp_path / "renamed.png"
    first.write_bytes(b"pixels")
    alias.write_bytes(b"pixels")
    with pytest.raises(ValueError, match="crosses splits"):
        check_source_splits({a: [first], b: [alias]})
    alias.write_bytes(b"other pixels")
    check_source_splits({a: [first], b: [alias]})
