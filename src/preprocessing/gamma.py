"""Gamma correction.

Non-linear intensity remap I_out = (I_in / 255)^gamma * 255.
gamma > 1 darkens midtones (compresses bright regions),
gamma < 1 brightens midtones. CXR readers often use gamma ~1.2-1.5 to
suppress the bright lung-field background and emphasize structures.
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from src.preprocessing._common import from_gray_uint8, to_gray_uint8


class GammaCorrection:
    def __init__(self, gamma: float = 1.2) -> None:
        self.gamma = gamma
        inv = 1.0 / max(gamma, 1e-6)
        self._lut = np.array(
            [((i / 255.0) ** inv) * 255 for i in range(256)],
            dtype=np.uint8,
        )

    def __call__(self, img: Image.Image) -> Image.Image:
        gray = to_gray_uint8(img)
        return from_gray_uint8(cv2.LUT(gray, self._lut))

    def __repr__(self) -> str:
        return f"Gamma({self.gamma})"
