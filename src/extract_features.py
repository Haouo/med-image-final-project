"""Forward-pass feature extraction with caching and resume support.

For each (regime, split, subset_id) we:
  1. Apply the preprocessing pipeline to each PIL image
  2. Apply the backbone's normalization + resize-to-224 transform
  3. Forward through the frozen backbone, take CLS token (768-dim)
  4. Cache (features, labels, patient_ids) to disk as a torch .pt file

Caching is resume-safe: an existing cache file is detected and skipped, so the
script can be re-run after interruptions. Cache files are named:
  cache/{regime}/{split}_{subset_id:02d}.pt
"""

from __future__ import annotations

import argparse
import gc
import logging
import time
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset as TorchDataset
from tqdm import tqdm

from src.backbones import Backbone, load_backbone
from src.data import (
    N_DISEASES,
    labels_to_binary,
    load_all_shards,
    patient_disjoint,
    patient_wise_split,
)
from src.preprocessing import N_FACTORS, subset_id_to_name, subset_id_to_transform

log = logging.getLogger("extract_features")


class PreprocessedCXRDataset(TorchDataset):
    """HuggingFace Dataset wrapper that applies preprocessing + backbone transform."""

    def __init__(self, hf_ds, preproc, base_transform) -> None:
        self.ds = hf_ds
        self.preproc = preproc
        self.base = base_transform

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, idx: int):
        row = self.ds[idx]
        img: Image.Image = row["image"]
        if img.mode != "RGB":
            img = img.convert("RGB")
        img = self.preproc(img)  # PIL -> PIL (with preprocessing applied)
        tensor = self.base(img)  # PIL -> (3, 224, 224) normalized tensor
        label_vec = labels_to_binary(row["label"]).astype(np.float32)
        return tensor, label_vec, int(row["Patient ID"])


def cache_path_for(cache_dir: Path, regime: str, split_name: str, subset_id: int) -> Path:
    return cache_dir / regime / f"{split_name}_{subset_id:02d}.pt"


def extract_one(
    *,
    regime: str,
    split_name: str,
    subset_id: int,
    hf_ds,
    backbone: Backbone,
    cache_dir: Path,
    batch_size: int = 64,
    num_workers: int = 4,
) -> tuple[Path, bool]:
    """Extract features for a single (regime, split, subset_id) combination.

    Returns (cache_path, skipped). skipped=True means an existing cache was reused.
    """
    out_path = cache_path_for(cache_dir, regime, split_name, subset_id)
    if out_path.exists():
        return out_path, True
    out_path.parent.mkdir(parents=True, exist_ok=True)

    preproc = subset_id_to_transform(subset_id)
    ds = PreprocessedCXRDataset(hf_ds, preproc, backbone.transform)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        pin_memory=False,
        persistent_workers=num_workers > 0,
    )

    all_feats: list[torch.Tensor] = []
    all_labels: list[np.ndarray] = []
    all_pids: list[int] = []

    desc = f"{regime}|{split_name}|{subset_id_to_name(subset_id)}"
    for batch_x, batch_y, batch_pid in tqdm(loader, desc=desc, leave=False):
        feats = backbone.extract_cls(batch_x)
        all_feats.append(feats)
        all_labels.append(batch_y.numpy())
        all_pids.extend(batch_pid.tolist())

    feats_arr = torch.cat(all_feats).numpy().astype(np.float32)
    labels_arr = np.concatenate(all_labels).astype(np.int8)
    pids_arr = np.asarray(all_pids, dtype=np.int32)

    torch.save(
        {
            "features": feats_arr,
            "labels": labels_arr,
            "patient_ids": pids_arr,
            "meta": {
                "regime": regime,
                "split": split_name,
                "subset_id": subset_id,
                "subset_name": subset_id_to_name(subset_id),
                "n_rows": len(feats_arr),
            },
        },
        out_path,
    )
    return out_path, False


def iter_jobs(
    regimes: Iterable[str], splits: Iterable[str], subsets: Iterable[int]
) -> Iterable[tuple[str, str, int]]:
    for regime in regimes:
        for split in splits:
            for sid in subsets:
                yield regime, split, sid


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract frozen-backbone CLS features.")
    parser.add_argument(
        "--regimes",
        nargs="+",
        default=["random", "imagenet", "rad_dino"],
        help="Pretraining regimes to extract features for.",
    )
    parser.add_argument(
        "--subsets",
        nargs="+",
        type=int,
        default=None,
        help="List of subset_ids in [0, 31]. Default: all 32.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val", "test"],
        help="Which splits to process.",
    )
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--cache_dir", type=Path, default=Path("cache"))
    parser.add_argument("--n_train_shards", type=int, default=7)
    parser.add_argument("--n_val_shards", type=int, default=1)
    parser.add_argument("--n_test_shards", type=int, default=2)
    parser.add_argument("--split_seed", type=int, default=42)
    parser.add_argument("--torch_threads", type=int, default=10)
    parser.add_argument(
        "--limit_per_split",
        type=int,
        default=None,
        help="If set, truncate each split to this many images (for fast mini-preview).",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s :: %(message)s",
        datefmt="%H:%M:%S",
    )

    subsets = (
        args.subsets if args.subsets is not None else list(range(1 << N_FACTORS))
    )
    torch.set_num_threads(args.torch_threads)
    torch.set_grad_enabled(False)

    log.info("Loading and concatenating HF shards (cache will be reused if present)...")
    combined = load_all_shards(
        n_train_shards=args.n_train_shards,
        n_val_shards=args.n_val_shards,
        n_test_shards=args.n_test_shards,
    )
    log.info("  combined dataset: %d rows", len(combined))
    log.info("Patient-wise re-splitting (seed=%d)...", args.split_seed)
    all_splits = patient_wise_split(combined, seed=args.split_seed)
    if not patient_disjoint(*all_splits.values()):
        log.error("Patient overlap detected - aborting to avoid AUROC inflation")
        return 1

    hf_datasets = {s: all_splits[s] for s in args.splits}
    if args.limit_per_split is not None:
        hf_datasets = {
            s: ds.select(range(min(args.limit_per_split, len(ds))))
            for s, ds in hf_datasets.items()
        }
    for s, ds in hf_datasets.items():
        log.info("  %s: %d rows, %d patients", s, len(ds), len(set(ds["Patient ID"])))

    jobs = list(iter_jobs(args.regimes, args.splits, subsets))
    log.info(
        "Total jobs: %d (%d regime x %d split x %d subset)",
        len(jobs),
        len(args.regimes),
        len(args.splits),
        len(subsets),
    )

    done = 0
    skipped = 0
    t_start = time.time()
    cur_regime: str | None = None
    backbone: Backbone | None = None

    for regime, split_name, sid in jobs:
        if regime != cur_regime:
            if backbone is not None:
                del backbone
                gc.collect()
            log.info("Loading backbone: %s", regime)
            backbone = load_backbone(regime)
            cur_regime = regime

        _, was_skipped = extract_one(
            regime=regime,
            split_name=split_name,
            subset_id=sid,
            hf_ds=hf_datasets[split_name],
            backbone=backbone,
            cache_dir=args.cache_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
        done += 1
        if was_skipped:
            skipped += 1

        if done % 5 == 0 or done == len(jobs):
            elapsed = time.time() - t_start
            remaining = (len(jobs) - done) * elapsed / max(done - skipped, 1)
            log.info(
                "Progress %d/%d (%.1f%%, %d skipped)  elapsed=%.1fm  ETA=%.1fm",
                done,
                len(jobs),
                done / len(jobs) * 100,
                skipped,
                elapsed / 60,
                remaining / 60,
            )

    log.info("Done. %d jobs total, %d skipped (cached).", len(jobs), skipped)
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
