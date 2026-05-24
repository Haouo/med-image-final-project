"""NIH ChestX-ray14 data loading and patient-wise subset selection.

We use the HuggingFace mirror `BahaaEldin0/NIH-Chest-Xray-14` which provides the
images embedded in parquet shards (~1.1k images per shard, native 1024x1024
grayscale). For the Shapley study we only need ~10k images, so we download a
small slice of shards rather than the full ~42 GB dataset.

The dataset already provides a patient-wise train/test/valid HF split so we
respect that boundary when constructing our subset: HF train -> our train+val,
HF test -> our test. This prevents image-level leakage from inflating AUROC.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import Dataset, VerificationMode, concatenate_datasets, load_dataset
from PIL import Image

log = logging.getLogger(__name__)

NIH_REPO: str = "BahaaEldin0/NIH-Chest-Xray-14"

# Canonical 14 NIH-CXR pathology labels (excluding "No Finding").
DISEASE_LABELS: tuple[str, ...] = (
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Effusion",
    "Emphysema",
    "Fibrosis",
    "Hernia",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pleural_Thickening",
    "Pneumonia",
    "Pneumothorax",
)
N_DISEASES: int = len(DISEASE_LABELS)
_LABEL_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(DISEASE_LABELS)}


def labels_to_binary(label_list: Iterable[str]) -> np.ndarray:
    """Multi-label list of disease names -> (14,) int8 binary vector."""
    vec = np.zeros(N_DISEASES, dtype=np.int8)
    for name in label_list:
        idx = _LABEL_TO_IDX.get(name)
        if idx is not None:
            vec[idx] = 1
    return vec


@dataclass(frozen=True)
class Split:
    name: str
    files: tuple[str, ...]


def make_split_spec(
    n_train_shards: int = 7,
    n_val_shards: int = 1,
    n_test_shards: int = 2,
) -> dict[str, Split]:
    """Map our (train/val/test) splits to specific HF parquet shards.

    Defaults (~11.2k images total, ~3 GB on disk):
        train: 7 shards from HF train  (~7.8k images)
        val  : 1 shard from HF train   (~1.1k images, distinct shard, distinct patients)
        test : 2 shards from HF test   (~2.2k images)

    Note: HF train and HF test are already patient-disjoint upstream, so taking
    train shards for both our train and our val keeps train/val patient-disjoint
    (different shards = different patient blocks in this mirror).
    """
    train_files = [f"data/train-{i:05d}-of-00073.parquet" for i in range(n_train_shards)]
    val_files = [
        f"data/train-{i:05d}-of-00073.parquet"
        for i in range(n_train_shards, n_train_shards + n_val_shards)
    ]
    test_files = [f"data/test-{i:05d}-of-00010.parquet" for i in range(n_test_shards)]
    return {
        "train": Split("train", tuple(train_files)),
        "val": Split("val", tuple(val_files)),
        "test": Split("test", tuple(test_files)),
    }


def load_split(split: Split) -> Dataset:
    """Load a Split's parquet shards into one HF Dataset."""
    log.info("Loading split %s: %d shards", split.name, len(split.files))
    return load_dataset(
        NIH_REPO,
        data_files={split.name: list(split.files)},
        split=split.name,
        verification_mode=VerificationMode.NO_CHECKS,
    )


def encode_labels(ds: Dataset) -> np.ndarray:
    """Convert string-list 'label' column to (N, 14) int8 binary matrix."""
    out = np.zeros((len(ds), N_DISEASES), dtype=np.int8)
    for i, lab_list in enumerate(ds["label"]):
        for name in lab_list:
            idx = _LABEL_TO_IDX.get(name)
            if idx is not None:
                out[i, idx] = 1
    return out


def patient_disjoint(*datasets: Dataset) -> bool:
    """Verify no Patient ID appears in more than one dataset."""
    sets = [set(ds["Patient ID"]) for ds in datasets]
    union_size = sum(len(s) for s in sets)
    merged_size = len(set().union(*sets))
    return union_size == merged_size


def load_all_shards(
    n_train_shards: int = 7,
    n_val_shards: int = 1,
    n_test_shards: int = 2,
) -> Dataset:
    """Concatenate all downloaded shards into a single Dataset.

    Used as the source for our own patient-wise re-split; the upstream HF
    train/test split is NOT patient-disjoint and would inflate AUROC if we
    used it directly.
    """
    spec = make_split_spec(n_train_shards, n_val_shards, n_test_shards)
    parts = [load_split(spec[s]) for s in ("train", "val", "test")]
    return concatenate_datasets(parts)


def patient_wise_split(
    ds: Dataset,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 42,
) -> dict[str, Dataset]:
    """Deterministically split a Dataset by Patient ID.

    Each Patient ID is assigned to exactly one split via a seeded random
    permutation, so multiple images from the same patient always land in the
    same split. Returns three Datasets ('train', 'val', 'test') that are
    patient-disjoint by construction.
    """
    if abs(train_frac + val_frac + test_frac - 1.0) > 1e-6:
        raise ValueError("Fractions must sum to 1.")

    pids = sorted(set(ds["Patient ID"]))
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(pids).tolist()
    n_pid = len(shuffled)
    n_train = int(n_pid * train_frac)
    n_val = int(n_pid * val_frac)

    train_pids = set(shuffled[:n_train])
    val_pids = set(shuffled[n_train : n_train + n_val])
    test_pids = set(shuffled[n_train + n_val :])

    all_pids = ds["Patient ID"]
    bucket: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    for i, p in enumerate(all_pids):
        if p in train_pids:
            bucket["train"].append(i)
        elif p in val_pids:
            bucket["val"].append(i)
        else:
            bucket["test"].append(i)

    return {name: ds.select(idxs) for name, idxs in bucket.items()}


def label_distribution(y: np.ndarray) -> pd.DataFrame:
    """Per-class positive rate; used for sanity-checking class imbalance."""
    df = pd.DataFrame(
        {
            "disease": DISEASE_LABELS,
            "n_positive": y.sum(axis=0),
            "prevalence": y.mean(axis=0),
        }
    )
    return df.sort_values("prevalence", ascending=False).reset_index(drop=True)


def iter_images_with_labels(ds: Dataset) -> Iterable[tuple[Image.Image, np.ndarray]]:
    """Yield (PIL Image, 14-dim binary label vector) for each row."""
    for i in range(len(ds)):
        row = ds[i]
        yield row["image"], labels_to_binary(row["label"])
