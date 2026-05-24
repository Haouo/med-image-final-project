"""Download NIH-14 subset shards, perform a patient-wise re-split, and report.

This script handles the upstream data leakage issue: the HuggingFace mirror's
train/test partition is NOT patient-disjoint. We download a fixed set of
shards (defaults: ~12k images, ~3 GB), concatenate them, then split by
Patient ID with a deterministic seed so that no patient appears in more than
one of our train / val / test splits.

Run via: uv run python scripts/download_nih_subset.py
"""

from __future__ import annotations

import logging
import sys
import time

from src.data import (
    encode_labels,
    label_distribution,
    load_all_shards,
    patient_disjoint,
    patient_wise_split,
)


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s :: %(message)s",
        datefmt="%H:%M:%S",
    )
    log = logging.getLogger("download")

    t0 = time.time()
    log.info("Loading all shards (7 train + 1 val + 2 test from HF mirror)...")
    combined = load_all_shards(n_train_shards=7, n_val_shards=1, n_test_shards=2)
    log.info("  -> %d total rows in %.1fs", len(combined), time.time() - t0)

    log.info("Re-splitting by Patient ID (70/15/15, seed=42)...")
    splits = patient_wise_split(
        combined, train_frac=0.70, val_frac=0.15, test_frac=0.15, seed=42
    )
    for name, ds in splits.items():
        log.info("  %s: %d images, %d unique patients", name, len(ds), len(set(ds["Patient ID"])))

    if not patient_disjoint(*splits.values()):
        log.error("Patient IDs overlap across new splits! Bug in patient_wise_split.")
        return 1
    log.info("OK: patient-wise disjoint across train/val/test")

    for name, ds in splits.items():
        y = encode_labels(ds)
        dist = label_distribution(y)
        log.info("Label distribution for %s (n=%d):", name, len(ds))
        for _, row in dist.iterrows():
            log.info(
                "  %-22s n=%5d  prevalence=%.3f",
                row["disease"],
                int(row["n_positive"]),
                row["prevalence"],
            )

    log.info("Done. Splits ready for extract_features.py.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
