"""Contrast Limited Adaptive Histogram Equalization (CLAHE).

Boosts local contrast in CXR by equalizing histograms within tile grids.
A staple of chest radiograph preprocessing literature.
"""

from __future__ import annotations

import cv2
from PIL import Image

from src.preprocessing._common import from_gray_uint8, to_gray_uint8


class CLAHE:
    def __init__(self, clip_limit: float = 2.0, tile_grid_size: int = 8) -> None:
        self.clip_limit = clip_limit
        self.tile_grid_size = tile_grid_size
        self._op = self._build()

    def _build(self) -> "cv2.CLAHE":
        return cv2.createCLAHE(
            clipLimit=self.clip_limit,
            tileGridSize=(self.tile_grid_size, self.tile_grid_size),
        )

    # cv2.CLAHE is a non-picklable C++ object; serialize only the parameters and
    # rebuild the operator in the unpickling process (DataLoader workers).
    def __getstate__(self) -> dict:
        return {"clip_limit": self.clip_limit, "tile_grid_size": self.tile_grid_size}

    def __setstate__(self, state: dict) -> None:
        self.clip_limit = state["clip_limit"]
        self.tile_grid_size = state["tile_grid_size"]
        self._op = self._build()

    def __call__(self, img: Image.Image) -> Image.Image:
        gray = to_gray_uint8(img)
        eq = self._op.apply(gray)
        return from_gray_uint8(eq)

    def __repr__(self) -> str:
        return f"CLAHE(clip={self.clip_limit}, tile={self.tile_grid_size})"
