"""One-shot post-extraction analysis for the Day-2 mini preview.

After `cache_mini/` has been populated by `src.extract_features`, this script:
  1. Runs the linear probe on every available (regime, subset) cache file.
  2. Writes the AUROC csv to `results/mini_auroc.csv`.
  3. Calls the plotting driver to produce `results/figures_mini/*.png`.
  4. Prints a macro summary suitable for cross-checking against slide numbers.

Usage:
  uv run python scripts/run_mini_analysis.py
"""

from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path

CACHE_DIR = Path("cache_mini")
OUT_CSV = Path("results/mini_auroc.csv")
OUT_FIG_DIR = Path("results/figures_mini")


def run(cmd: list[str], log: logging.Logger) -> None:
    log.info("$ %s", " ".join(cmd))
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0:
        log.error("Command exited %d", res.returncode)
        sys.exit(res.returncode)


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s :: %(message)s",
        datefmt="%H:%M:%S",
    )
    log = logging.getLogger("mini-analysis")

    if not CACHE_DIR.exists():
        log.error("Cache dir %s does not exist - run extract_features first.", CACHE_DIR)
        return 1

    cache_files = list(CACHE_DIR.rglob("*.pt"))
    log.info("Found %d cache files in %s", len(cache_files), CACHE_DIR)
    if not cache_files:
        log.error("No .pt files in cache_mini - extraction is not done yet.")
        return 1

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    OUT_FIG_DIR.mkdir(parents=True, exist_ok=True)

    log.info("Step 1/2: linear probe on cache_mini")
    run(
        [
            "uv",
            "run",
            "python",
            "-m",
            "src.linear_probe",
            "--cache_dir",
            str(CACHE_DIR),
            "--out",
            str(OUT_CSV),
        ],
        log,
    )

    log.info("Step 2/2: produce plots")
    run(
        [
            "uv",
            "run",
            "python",
            "scripts/make_plots.py",
            "--auroc_csv",
            str(OUT_CSV),
            "--out_dir",
            str(OUT_FIG_DIR),
            "--title_prefix",
            "Mini Preview: ",
        ],
        log,
    )

    log.info("Done. Figures in %s", OUT_FIG_DIR)
    return 0


if __name__ == "__main__":
    sys.exit(main())
