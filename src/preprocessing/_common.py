"""Shared helpers for preprocessing transforms.

All CXR preprocessing operates on a single grayscale channel and then expands
to 3-channel RGB for downstream model consumption (backbones expect RGB).
"""

from __future__ import annotations

import numpy as np
from PIL import Image


def to_gray_uint8(img: Image.Image) -> np.ndarray:
    """PIL Image -> uint8 grayscale ndarray of shape (H, W)."""
    return np.array(img.convert("L"), dtype=np.uint8)


def from_gray_uint8(arr: np.ndarray) -> Image.Image:
    """uint8 grayscale ndarray -> 3-channel RGB PIL Image (replicated channels)."""
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    rgb = np.stack([arr, arr, arr], axis=-1)
    return Image.fromarray(rgb, mode="RGB")
