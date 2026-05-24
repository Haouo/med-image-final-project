"""Per-image histogram normalization.

Z-scores the grayscale intensity distribution, then rescales to [0, 255].
Removes per-image brightness/contrast bias inherited from acquisition device.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from src.preprocessing._common import from_gray_uint8, to_gray_uint8


class HistNorm:
    def __init__(self, eps: float = 1e-6) -> None:
        self.eps = eps

    def __call__(self, img: Image.Image) -> Image.Image:
        gray = to_gray_uint8(img).astype(np.float32)
        z = (gray - gray.mean()) / (gray.std() + self.eps)
        # rescale z to [0, 255] via robust 1st-99th percentile
        lo, hi = np.percentile(z, [1, 99])
        z = np.clip((z - lo) / max(hi - lo, self.eps), 0, 1) * 255.0
        return from_gray_uint8(z)

    def __repr__(self) -> str:
        return "HistNorm(z-score + p1-p99 rescale)"
