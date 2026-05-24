"""Subset-id to torchvision Compose pipeline.

Five preprocessing factors are encoded as bits of a 5-bit subset_id (0..31).
The transforms are always applied in the same fixed canonical order regardless
of which subset of bits is set; this matters for the Shapley analysis because
otherwise the marginal contribution would depend on permutation, confounding
the additive decomposition.

Canonical order (denoise -> CLAHE -> gamma -> hist_norm -> lung_crop) reflects
common CXR preprocessing literature: noise-suppression first, then contrast
adjustments, then geometric crop last.
"""

from __future__ import annotations

from collections.abc import Callable

from PIL import Image
from torchvision.transforms import Compose

from src.preprocessing.clahe import CLAHE
from src.preprocessing.denoise import GaussianDenoise
from src.preprocessing.gamma import GammaCorrection
from src.preprocessing.hist_norm import HistNorm
from src.preprocessing.lung_crop import LungCropApprox

PreprocessFn = Callable[[Image.Image], Image.Image]

# (name, transform-instance) in CANONICAL APPLICATION ORDER.
# Bit i of subset_id <=> PREPROCESS_FACTORS[i].
PREPROCESS_FACTORS: list[tuple[str, PreprocessFn]] = [
    ("denoise", GaussianDenoise(sigma=1.0, ksize=5)),
    ("clahe", CLAHE(clip_limit=2.0, tile_grid_size=8)),
    ("gamma", GammaCorrection(gamma=1.2)),
    ("hist_norm", HistNorm()),
    ("lung_crop", LungCropApprox(crop_ratio=0.85)),
]
N_FACTORS: int = len(PREPROCESS_FACTORS)
FACTOR_NAMES: tuple[str, ...] = tuple(name for name, _ in PREPROCESS_FACTORS)


def subset_id_to_transform(subset_id: int) -> Compose:
    """Convert a 5-bit subset_id into a torchvision Compose pipeline.

    Bit i set means apply PREPROCESS_FACTORS[i]. Empty subset (subset_id=0)
    returns an identity Compose (no operations).
    """
    if not 0 <= subset_id < (1 << N_FACTORS):
        raise ValueError(f"subset_id must be in [0, {1 << N_FACTORS}), got {subset_id}")
    ops = [
        transform
        for i, (_, transform) in enumerate(PREPROCESS_FACTORS)
        if (subset_id >> i) & 1
    ]
    return Compose(ops)


def subset_id_to_name(subset_id: int) -> str:
    """Bit-string label, e.g. '00000' (baseline) or '11111' (all preproc).

    Bit positions read left-to-right correspond to PREPROCESS_FACTORS[0..N-1].
    """
    return "".join(str((subset_id >> i) & 1) for i in range(N_FACTORS))


def subset_id_to_factor_list(subset_id: int) -> list[str]:
    """Names of the active factors in canonical order."""
    return [name for i, (name, _) in enumerate(PREPROCESS_FACTORS) if (subset_id >> i) & 1]
