"""Validation and loading for project class masks."""

from pathlib import Path

import numpy as np


def validate_mask(
    mask: np.ndarray, *, shape: tuple[int, int] | None = None, source: object = "mask"
) -> np.ndarray:
    """Require a two-dimensional background=0, defect=1 class map."""
    if mask is None or mask.ndim != 2 or (shape is not None and mask.shape != shape):
        raise ValueError(f"Unexpected mask shape at {source}: {getattr(mask, 'shape', None)}")
    values = np.unique(mask)
    if not np.isin(values, (0, 1)).all():
        raise ValueError(f"Unexpected class IDs at {source}: {values}")
    return mask


def read_mask(path: Path) -> np.ndarray:
    """Read a class PNG without converting palette indices or class values."""
    from PIL import Image

    with Image.open(path) as image:
        return validate_mask(np.asarray(image), source=path)
