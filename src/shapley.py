r"""Shapley value attribution for preprocessing factors.

Given a value function v: subsets -> scalar (here, macro-AUROC on test set),
the Shapley value of factor i is:

    phi_i = sum_{S subset of N \ {i}}  w(|S|, n) * (v(S U {i}) - v(S))

with weight w(s, n) = s! * (n - s - 1)! / n!. The Shapley value decomposes the
joint effect of all factors into per-factor contributions in a way that
satisfies efficiency, symmetry, null-player, and additivity axioms.

For our 5-factor design, the full enumeration is cheap: 2^5 = 32 subsets x 5
factors x 16 paired-subset evaluations per factor = trivial. We implement
exact Shapley rather than Monte Carlo since the cost is negligible compared to
the upstream feature extraction.

We also expose a simpler "marginal vs baseline" helper for partial-coverage
cases (e.g. the Day-2 mini preview which only has 4 subsets).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.preprocessing import FACTOR_NAMES, N_FACTORS


def _shapley_weights(n: int) -> np.ndarray:
    """Precompute s! * (n - s - 1)! / n! for s in [0, n-1]."""
    w = np.zeros(n)
    n_fact = math.factorial(n)
    for s in range(n):
        w[s] = math.factorial(s) * math.factorial(n - s - 1) / n_fact
    return w


def exact_shapley(values: Mapping[int, float], n_factors: int = N_FACTORS) -> np.ndarray:
    """Exact Shapley values from a fully enumerated value dict.

    Args:
        values: dict mapping subset_id (int in [0, 2^n)) to scalar value v(S).
        n_factors: number of factors n (default 5).

    Returns:
        np.ndarray of shape (n_factors,), Shapley value per factor.

    Raises ValueError if any of the 2^n subset_ids is missing.
    """
    required = set(range(1 << n_factors))
    if set(values.keys()) != required:
        missing = required - set(values.keys())
        raise ValueError(f"exact_shapley requires all 2^{n_factors} subsets; missing {sorted(missing)[:5]}")

    w = _shapley_weights(n_factors)
    phi = np.zeros(n_factors)
    for i in range(n_factors):
        bit = 1 << i
        for S in range(1 << n_factors):
            if S & bit:  # i must NOT be in S
                continue
            s_size = bin(S).count("1")
            phi[i] += w[s_size] * (values[S | bit] - values[S])
    return phi


def sensitivity_score(phi: np.ndarray) -> float:
    """Sum of absolute Shapley values; single-number 'how much does preprocessing matter'."""
    return float(np.sum(np.abs(phi)))


@dataclass(frozen=True)
class ShapleyResult:
    regime: str
    phi: np.ndarray            # shape (n_factors,)
    factor_names: tuple[str, ...]
    sensitivity: float


def shapley_per_regime(df: pd.DataFrame, n_factors: int = N_FACTORS) -> dict[str, ShapleyResult]:
    """From a long-form AUROC DataFrame, compute one ShapleyResult per regime.

    Expected columns: ['regime', 'subset_id', 'auroc_macro'] where auroc_macro
    is the value function v(S) (typically macro-AUROC across all diseases).
    """
    out: dict[str, ShapleyResult] = {}
    for regime, sub in df.groupby("regime"):
        values = dict(zip(sub["subset_id"], sub["auroc_macro"]))
        phi = exact_shapley(values, n_factors)
        out[regime] = ShapleyResult(
            regime=str(regime),
            phi=phi,
            factor_names=tuple(FACTOR_NAMES[:n_factors]),
            sensitivity=sensitivity_score(phi),
        )
    return out


def marginal_vs_baseline(
    values: Mapping[int, float], baseline_id: int = 0
) -> dict[int, float]:
    """For partial-coverage analysis: marginal effect of each available subset
    relative to the baseline (typically subset_id=0 = no preprocessing).

    Returns dict mapping subset_id -> v(subset) - v(baseline).
    """
    if baseline_id not in values:
        raise ValueError(f"baseline_id={baseline_id} not in values")
    base = values[baseline_id]
    return {sid: v - base for sid, v in values.items()}
