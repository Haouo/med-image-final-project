"""Linear probe on cached CLS features, per (regime, subset_id) x disease.

For every available cached feature tensor we fit a sklearn LogisticRegression
on standardized train features, then score test-set AUROC for each of the 14
NIH disease labels. Outputs a tidy CSV that downstream Shapley / plotting code
will consume.

Per-disease class imbalance is significant (Hernia ~0.3%, Infiltration ~18%);
we use `class_weight='balanced'` so the logistic objective up-weights the
minority class. We standardize features per-experiment using train statistics.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from src.data import DISEASE_LABELS, N_DISEASES
from src.preprocessing import N_FACTORS, subset_id_to_name

log = logging.getLogger("linear_probe")


def load_cache(cache_dir: Path, regime: str, split: str, subset_id: int) -> dict:
    p = cache_dir / regime / f"{split}_{subset_id:02d}.pt"
    return torch.load(p, weights_only=False)


def linear_probe_one(
    cache_dir: Path,
    regime: str,
    subset_id: int,
    *,
    C: float = 1.0,
    max_iter: int = 1000,
    use_val_for_C: bool = False,
) -> list[dict]:
    """Fit 14 one-vs-rest logistic regressions and report per-disease test AUROC."""
    tr = load_cache(cache_dir, regime, "train", subset_id)
    te = load_cache(cache_dir, regime, "test", subset_id)

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(tr["features"])
    X_te = scaler.transform(te["features"])
    y_tr = tr["labels"]
    y_te = te["labels"]

    results: list[dict] = []
    for d_idx in range(N_DISEASES):
        y_tr_d = y_tr[:, d_idx].astype(int)
        y_te_d = y_te[:, d_idx].astype(int)
        n_pos_tr = int(y_tr_d.sum())
        n_pos_te = int(y_te_d.sum())
        if n_pos_tr < 5 or n_pos_te < 1 or n_pos_tr == len(y_tr_d):
            auroc = float("nan")
        else:
            clf = LogisticRegression(
                C=C, max_iter=max_iter, class_weight="balanced"
            )
            clf.fit(X_tr, y_tr_d)
            scores = clf.predict_proba(X_te)[:, 1]
            auroc = float(roc_auc_score(y_te_d, scores))
        results.append(
            {
                "regime": regime,
                "subset_id": subset_id,
                "subset_name": subset_id_to_name(subset_id),
                "disease": DISEASE_LABELS[d_idx],
                "n_pos_train": n_pos_tr,
                "n_pos_test": n_pos_te,
                "auroc": auroc,
            }
        )
    return results


def discover_complete_jobs(
    cache_dir: Path, regimes: list[str]
) -> list[tuple[str, int]]:
    """Enumerate (regime, subset_id) pairs that have train + test caches present."""
    jobs: list[tuple[str, int]] = []
    for regime in regimes:
        d = cache_dir / regime
        if not d.exists():
            continue
        sids: set[int] = set()
        for f in d.glob("train_*.pt"):
            try:
                sids.add(int(f.stem.split("_")[1]))
            except ValueError:
                continue
        for sid in sorted(sids):
            train_p = d / f"train_{sid:02d}.pt"
            test_p = d / f"test_{sid:02d}.pt"
            if train_p.exists() and test_p.exists():
                jobs.append((regime, sid))
    return jobs


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--regimes", nargs="+", default=["random", "imagenet", "rad_dino"]
    )
    parser.add_argument(
        "--subsets",
        nargs="+",
        type=int,
        default=None,
        help="If unset, auto-discover all cached (regime, subset) pairs.",
    )
    parser.add_argument("--cache_dir", type=Path, default=Path("cache"))
    parser.add_argument("--out", type=Path, default=Path("results/auroc.csv"))
    parser.add_argument("--C", type=float, default=1.0)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s :: %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.subsets is None:
        jobs = discover_complete_jobs(args.cache_dir, args.regimes)
    else:
        jobs = [(r, s) for r in args.regimes for s in args.subsets]

    if not jobs:
        log.error("No cached features found. Run extract_features.py first.")
        return 1

    log.info("Running linear probe on %d (regime, subset) combinations", len(jobs))
    args.out.parent.mkdir(parents=True, exist_ok=True)

    all_results: list[dict] = []
    t0 = time.time()
    for i, (regime, sid) in enumerate(jobs, 1):
        log.info("  [%d/%d] %s / subset %02d (%s)", i, len(jobs), regime, sid, subset_id_to_name(sid))
        results = linear_probe_one(args.cache_dir, regime, sid, C=args.C)
        all_results.extend(results)

    elapsed = time.time() - t0
    df = pd.DataFrame(all_results)
    df.to_csv(args.out, index=False)
    log.info("Wrote %d rows to %s in %.1fs", len(df), args.out, elapsed)

    # Macro summary (averaging AUROC across the 14 diseases, ignoring NaN)
    summary = (
        df.groupby(["regime", "subset_id", "subset_name"])
        .agg(
            auroc_macro=("auroc", "mean"),
            auroc_std=("auroc", "std"),
            n_valid=("auroc", lambda x: x.notna().sum()),
        )
        .reset_index()
        .sort_values(["regime", "subset_id"])
    )
    log.info("\nMacro AUROC by regime x subset:\n%s", summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
