"""Spatial denoising.

Light Gaussian blur (sigma ~ 1.0 px on 512x512 input) as a fast, deterministic
denoising step. We pick Gaussian over Non-Local Means because the NLM compute
cost would dominate the preprocessing pipeline on CPU; the Shapley analysis
only requires *any* denoising step that is consistently applied, not a
specific algorithm.
"""

from __future__ import annotations

import cv2
from PIL import Image

from src.preprocessing._common import from_gray_uint8, to_gray_uint8


class GaussianDenoise:
    def __init__(self, sigma: float = 1.0, ksize: int = 5) -> None:
        self.sigma = sigma
        self.ksize = ksize if ksize % 2 == 1 else ksize + 1

    def __call__(self, img: Image.Image) -> Image.Image:
        gray = to_gray_uint8(img)
        blurred = cv2.GaussianBlur(gray, (self.ksize, self.ksize), self.sigma)
        return from_gray_uint8(blurred)

    def __repr__(self) -> str:
        return f"GaussianDenoise(sigma={self.sigma}, ksize={self.ksize})"
