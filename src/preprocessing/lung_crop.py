"""Lung-field crop (approximate, heuristic).

Crops the central inner region of the CXR to roughly contain the lung fields,
removing the borders (which often include patient labels, edge artefacts, or
black padding). We use a simple centered crop at a fixed area ratio rather
than a learned lung-segmentation model.

Rationale for the heuristic:
- A proper lung-segmentation U-Net adds another dependency and ~20 ms/image of
  CPU cost, which is non-trivial when stacked across 960k forward passes.
- For the Shapley analysis what matters is that "lung_crop" is a consistent
  operation across subsets. The Shapley value reports the marginal effect of
  applying *this specific cropping rule*, not "the ideal lung crop".
- Limitation goes in the discussion section of the writeup.
"""

from __future__ import annotations

from PIL import Image


class LungCropApprox:
    def __init__(self, crop_ratio: float = 0.85) -> None:
        if not 0 < crop_ratio <= 1:
            raise ValueError("crop_ratio must be in (0, 1]")
        self.crop_ratio = crop_ratio

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        new_w = int(w * self.crop_ratio)
        new_h = int(h * self.crop_ratio)
        left = (w - new_w) // 2
        top = (h - new_h) // 2
        return img.crop((left, top, left + new_w, top + new_h))

    def __repr__(self) -> str:
        return f"LungCropApprox(ratio={self.crop_ratio})"
