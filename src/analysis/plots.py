"""Plotting helpers for the preprocessing x pretraining-regime study.

Produces presentation-grade matplotlib figures from the auroc.csv / shapley
outputs. Style is deliberately minimal (no seaborn theme bombs) so the figures
read clearly on a projector and can be embedded in slides without re-styling.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.preprocessing import FACTOR_NAMES, N_FACTORS

REGIME_DISPLAY: dict[str, str] = {
    "random": "Random Init",
    "imagenet": "ImageNet ViT-B",
    "rad_dino": "Rad-DINO (SSL-on-CXR)",
}
REGIME_ORDER: tuple[str, ...] = ("random", "imagenet", "rad_dino")
REGIME_COLORS: dict[str, str] = {
    "random": "#999999",
    "imagenet": "#4C72B0",
    "rad_dino": "#C44E52",
}


def _macro_auroc(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse per-disease rows to macro (mean) AUROC per (regime, subset)."""
    return (
        df.groupby(["regime", "subset_id", "subset_name"], as_index=False)
        .agg(auroc_macro=("auroc", "mean"), n_valid=("auroc", lambda s: s.notna().sum()))
    )


def plot_macro_auroc_bars(
    df: pd.DataFrame, out_path: Path, *, title: str | None = None
) -> Path:
    """Grouped bar chart: macro AUROC per subset, color-grouped by regime.

    Suitable for the Day-2 mini preview when only a few subsets are present.
    """
    macro = _macro_auroc(df)
    subsets = sorted(macro["subset_id"].unique())
    regimes_present = [r for r in REGIME_ORDER if r in macro["regime"].unique()]

    width = 0.8 / max(len(regimes_present), 1)
    x = np.arange(len(subsets))
    fig, ax = plt.subplots(figsize=(max(6, 1.2 * len(subsets)), 4.5))

    for k, regime in enumerate(regimes_present):
        sub = macro[macro["regime"] == regime].set_index("subset_id").reindex(subsets)
        offsets = x + (k - (len(regimes_present) - 1) / 2) * width
        ax.bar(
            offsets,
            sub["auroc_macro"].values,
            width=width,
            label=REGIME_DISPLAY.get(regime, regime),
            color=REGIME_COLORS.get(regime, None),
            edgecolor="black",
            linewidth=0.4,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(
        [macro[macro["subset_id"] == s]["subset_name"].iloc[0] for s in subsets],
        rotation=0,
    )
    ax.set_xlabel("Preprocessing subset (bits: denoise, clahe, gamma, hist_norm, lung_crop)")
    ax.set_ylabel("Macro AUROC (test, 14 diseases avg)")
    ax.set_ylim(0.45, 1.0)
    ax.axhline(0.5, color="black", linewidth=0.7, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", frameon=False)
    if title:
        ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_marginal_vs_baseline(
    df: pd.DataFrame, out_path: Path, *, title: str | None = None
) -> Path:
    """Per-regime bar chart of (macro AUROC of subset) - (macro AUROC of baseline=0).

    Useful when only a partial set of subsets is available (e.g. 4-subset mini preview)
    and exact Shapley is not yet computable.
    """
    macro = _macro_auroc(df)
    regimes_present = [r for r in REGIME_ORDER if r in macro["regime"].unique()]
    if not regimes_present:
        raise ValueError("No known regimes in df")

    fig, axes = plt.subplots(
        1, len(regimes_present), figsize=(4 * len(regimes_present), 4), sharey=True
    )
    if len(regimes_present) == 1:
        axes = [axes]

    for ax, regime in zip(axes, regimes_present):
        sub = macro[macro["regime"] == regime]
        base = sub[sub["subset_id"] == 0]["auroc_macro"]
        if base.empty:
            ax.set_title(f"{REGIME_DISPLAY.get(regime, regime)}\n(no baseline subset_id=0)")
            continue
        baseline_val = float(base.iloc[0])
        non_base = sub[sub["subset_id"] != 0].sort_values("subset_id")
        deltas = non_base["auroc_macro"].values - baseline_val
        labels = non_base["subset_name"].values
        ax.bar(
            np.arange(len(deltas)),
            deltas,
            color=REGIME_COLORS.get(regime, "#888"),
            edgecolor="black",
            linewidth=0.4,
        )
        ax.axhline(0.0, color="black", linewidth=0.7)
        ax.set_xticks(np.arange(len(deltas)))
        ax.set_xticklabels(labels, rotation=0, fontsize=9)
        ax.set_title(REGIME_DISPLAY.get(regime, regime))
        ax.set_xlabel("Preprocessing subset")
        ax.grid(axis="y", alpha=0.25)

    axes[0].set_ylabel(r"$\Delta$ Macro AUROC vs baseline")
    if title:
        fig.suptitle(title, y=1.02)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_shapley_by_regime(
    shapley_phi: dict[str, np.ndarray],
    out_path: Path,
    *,
    factor_names: tuple[str, ...] = FACTOR_NAMES,
    title: str | None = None,
) -> Path:
    """Grouped bar chart of Shapley values: x = factor, color = regime.

    `shapley_phi` maps regime name to (n_factors,) Shapley vector.
    """
    regimes_present = [r for r in REGIME_ORDER if r in shapley_phi]
    n = len(factor_names)
    width = 0.8 / max(len(regimes_present), 1)
    x = np.arange(n)

    fig, ax = plt.subplots(figsize=(max(6, 1.2 * n), 4.5))
    for k, regime in enumerate(regimes_present):
        offsets = x + (k - (len(regimes_present) - 1) / 2) * width
        ax.bar(
            offsets,
            shapley_phi[regime],
            width=width,
            label=REGIME_DISPLAY.get(regime, regime),
            color=REGIME_COLORS.get(regime, None),
            edgecolor="black",
            linewidth=0.4,
        )
    ax.axhline(0, color="black", linewidth=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(factor_names, rotation=15, ha="right")
    ax.set_ylabel(r"Shapley value $\phi$ (units of macro AUROC)")
    ax.legend(loc="best", frameon=False)
    if title:
        ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path
