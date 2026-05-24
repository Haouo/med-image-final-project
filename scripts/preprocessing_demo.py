"""Render a side-by-side comparison of each preprocessing on a real CXR.

Output: results/figures_mini/preprocessing_demo.png
  Row 1: Original | +denoise | +CLAHE | +gamma | +hist_norm | +lung_crop | All five

The image is selected from our val split (patient-disjoint from train) so
re-running with a different seed/split surfaces a different patient and lets
us sanity-check visual robustness.

Usage:
  uv run python scripts/preprocessing_demo.py [--index 0]
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.data import load_all_shards, patient_wise_split
from src.preprocessing import FACTOR_NAMES, PREPROCESS_FACTORS

OUT_PATH = Path("results/figures_mini/preprocessing_demo.png")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=int, default=0, help="Index into the val split")
    parser.add_argument("--split", default="val", choices=("train", "val", "test"))
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s :: %(message)s",
        datefmt="%H:%M:%S",
    )
    log = logging.getLogger("preproc-demo")

    log.info("Loading shards + patient-wise split...")
    combined = load_all_shards()
    splits = patient_wise_split(combined, seed=42)
    ds = splits[args.split]

    row = ds[args.index]
    img = row["image"]
    if img.mode != "RGB":
        img = img.convert("RGB")
    labels = row["label"]
    pid = row["Patient ID"]
    log.info("Sample: Patient ID=%s, labels=%s, image size=%s", pid, labels, img.size)

    # Apply each factor individually
    individual = []
    for name, op in PREPROCESS_FACTORS:
        individual.append((name, op(img)))
    # All five (compose)
    all_five = img
    for _, op in PREPROCESS_FACTORS:
        all_five = op(all_five)

    titles = ["Original"] + [f"+{n}" for n in FACTOR_NAMES] + ["All five"]
    images = [img] + [im for _, im in individual] + [all_five]

    fig, axes = plt.subplots(1, len(titles), figsize=(2.2 * len(titles), 3))
    for ax, title, im in zip(axes, titles, images):
        ax.imshow(np.array(im.convert("L")), cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    fig.suptitle(
        f"Patient {pid} | labels={'/'.join(labels) if labels else 'No Finding'}",
        y=1.04,
        fontsize=10,
    )
    fig.tight_layout()

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=160, bbox_inches="tight")
    plt.close(fig)
    log.info("Wrote %s", OUT_PATH)
    return 0


if __name__ == "__main__":
    sys.exit(main())
