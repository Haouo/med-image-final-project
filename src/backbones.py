"""Three pretraining-regime backbones with a unified frozen-CLS extraction API.

All regimes consume 224x224 RGB images and emit a 768-dim CLS token.

- random:   ViT-B/16 randomly initialized (via timm)
- imagenet: ViT-B/16 ImageNet-1k pretrained (via timm)
- rad_dino: DINOv2 ViT-B/14 pretrained on chest X-rays (microsoft/rad-dino),
            position embedding interpolated from native 518x518 to 224x224

Rationale for unifying input to 224x224: CPU forward-pass cost for ViT scales
roughly with N^2 (number of patches), so dropping Rad-DINO from 518 to 224
is ~25x faster. Trades a small absolute-AUROC hit on Rad-DINO for tractable
compute on the Linux workstation (i7-12700, no GPU).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image

INPUT_SIZE: int = 224
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

# Single shared input transform: all regimes see the same pixels for a given
# (image, preprocessing-subset) pair. The "preprocessing" we study is upstream
# of this transform; this transform is the fixed model-input bridge.
_BASE_TRANSFORM: Callable[[Image.Image], torch.Tensor] = T.Compose(
    [
        T.Resize(INPUT_SIZE, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(INPUT_SIZE),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
)


def _extract_timm_cls(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """timm ViT: forward_features returns (B, 1+N_patches, D); take CLS at index 0."""
    feats = model.forward_features(x)
    return feats[:, 0]


def _extract_hf_dino_cls(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """HuggingFace Dinov2Model: last_hidden_state is (B, 1+N_patches, D)."""
    out = model(x, interpolate_pos_encoding=True)
    return out.last_hidden_state[:, 0]


@dataclass(frozen=True)
class Backbone:
    """Frozen backbone with a regime tag and a CLS extraction function."""

    name: str
    model: nn.Module
    transform: Callable[[Image.Image], torch.Tensor]
    _extract: Callable[[nn.Module, torch.Tensor], torch.Tensor]

    @torch.no_grad()
    def extract_cls(self, batch: torch.Tensor) -> torch.Tensor:
        """batch: (B, 3, 224, 224) float tensor on the model's device.

        Returns: (B, 768) CLS embeddings on CPU.
        """
        feats = self._extract(self.model, batch)
        return feats.detach().cpu()


def load_random_vit_b16(device: str = "cpu") -> Backbone:
    import timm

    model = timm.create_model("vit_base_patch16_224", pretrained=False)
    model = model.to(device).eval()
    return Backbone(
        name="random",
        model=model,
        transform=_BASE_TRANSFORM,
        _extract=_extract_timm_cls,
    )


def load_imagenet_vit_b16(device: str = "cpu") -> Backbone:
    import timm

    model = timm.create_model("vit_base_patch16_224", pretrained=True)
    model = model.to(device).eval()
    return Backbone(
        name="imagenet",
        model=model,
        transform=_BASE_TRANSFORM,
        _extract=_extract_timm_cls,
    )


def load_rad_dino(device: str = "cpu") -> Backbone:
    from transformers import AutoModel

    model = AutoModel.from_pretrained("microsoft/rad-dino")
    model = model.to(device).eval()
    return Backbone(
        name="rad_dino",
        model=model,
        transform=_BASE_TRANSFORM,
        _extract=_extract_hf_dino_cls,
    )


REGIME_LOADERS: dict[str, Callable[..., Backbone]] = {
    "random": load_random_vit_b16,
    "imagenet": load_imagenet_vit_b16,
    "rad_dino": load_rad_dino,
}


def load_backbone(regime: str, device: str = "cpu") -> Backbone:
    if regime not in REGIME_LOADERS:
        raise ValueError(f"Unknown regime '{regime}'. Available: {sorted(REGIME_LOADERS)}")
    return REGIME_LOADERS[regime](device=device)


def pick_device() -> str:
    """Best available device. Prefers MPS on macOS, CUDA on Linux, else CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
