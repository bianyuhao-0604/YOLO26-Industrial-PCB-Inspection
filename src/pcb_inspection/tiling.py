"""Patch640 coordinates and Hann-weighted class-map voting."""

from collections.abc import Iterable

import numpy as np

PATCH_SIZE = 640
STRIDE = 480


def get_positions(length: int, size: int = PATCH_SIZE, stride: int = STRIDE) -> list[int]:
    """Append a trailing tile flush with the right or bottom border."""
    if not 0 < stride <= size or length < size:
        raise ValueError(f"Invalid tiling dimensions: {length=}, {size=}, {stride=}")
    last = length - size
    positions = list(range(0, last + 1, stride))
    if positions[-1] != last:
        positions.append(last)
    return positions


def coordinates(height: int, width: int) -> list[tuple[int, int]]:
    """Return (x, y) coordinates in row-major order."""
    return [(x, y) for y in get_positions(height) for x in get_positions(width)]


def fuse_votes(shape: tuple[int, int], votes: Iterable[tuple[int, int, np.ndarray]]) -> np.ndarray:
    """Fuse hard labels in traversal order. The output is a vote ratio."""
    window = np.hanning(PATCH_SIZE).astype(np.float32)
    weight = np.maximum(np.outer(window, window), 0.05)
    vote_sum = np.zeros(shape, dtype=np.float32)
    weight_sum = np.zeros(shape, dtype=np.float32)
    for x, y, mask in votes:
        region = np.s_[y : y + PATCH_SIZE, x : x + PATCH_SIZE]
        vote_sum[region] += mask.astype(np.float32) * weight
        weight_sum[region] += weight
    if np.any(weight_sum <= 0):
        raise RuntimeError("Uncovered pixels detected")
    return (vote_sum / weight_sum).astype(np.float32)


def threshold_votes(votes: np.ndarray, threshold: float) -> np.ndarray:
    """Convert hard-vote ratios to class IDs using the inclusive cutoff."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Vote threshold must be between 0 and 1")
    return (votes >= threshold).astype(np.uint8)
