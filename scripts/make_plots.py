"""Driver: read AUROC csv, produce mini/full figures + Shapley analysis if complete.

Usage:
  uv run python scripts/make_plots.py \
      --auroc_csv results/auroc.csv \
      --out_dir   results/figures \
      --title_prefix "Mini Preview: "
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from src.analysis.plots import (
    plot_macro_auroc_bars,
    plot_marginal_vs_baseline,
    plot_shapley_by_regime,
)
from src.preprocessing import N_FACTORS
from src.shapley import shapley_per_regime


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--auroc_csv", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--title_prefix", default="")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s :: %(message)s",
        datefmt="%H:%M:%S",
    )
    log = logging.getLogger("plots")

    df = pd.read_csv(args.auroc_csv)
    log.info("Loaded %d auroc rows from %s", len(df), args.auroc_csv)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    p1 = plot_macro_auroc_bars(
        df,
        args.out_dir / "macro_auroc.png",
        title=f"{args.title_prefix}Macro AUROC by regime x preprocessing subset",
    )
    log.info("Wrote %s", p1)

    p2 = plot_marginal_vs_baseline(
        df,
        args.out_dir / "marginal_vs_baseline.png",
        title=f"{args.title_prefix}Preprocessing effect vs baseline (subset 00000)",
    )
    log.info("Wrote %s", p2)

    # Shapley only if every regime has all 2^N_FACTORS subsets
    macro = (
        df.groupby(["regime", "subset_id"], as_index=False)
        .agg(auroc_macro=("auroc", "mean"))
    )
    n_subsets_per_regime = macro.groupby("regime")["subset_id"].nunique()
    required = 1 << N_FACTORS
    if (n_subsets_per_regime == required).all():
        log.info("All %d subsets present per regime; computing exact Shapley.", required)
        shap = shapley_per_regime(macro)
        for regime, res in shap.items():
            log.info(
                "  %-10s sensitivity=%.4f  phi=%s",
                regime,
                res.sensitivity,
                {f: round(v, 4) for f, v in zip(res.factor_names, res.phi)},
            )
        p3 = plot_shapley_by_regime(
            {r: res.phi for r, res in shap.items()},
            args.out_dir / "shapley.png",
            title=f"{args.title_prefix}Shapley values by regime",
        )
        log.info("Wrote %s", p3)
    else:
        log.info(
            "Subsets-per-regime: %s (need %d for Shapley); skipping Shapley plot.",
            dict(n_subsets_per_regime),
            required,
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
