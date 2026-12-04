"""Reproducible build script for HS-DRAD experimental figures (Figures 2-7).

Usage:
  python visualization/build_all_figures.py
  python visualization/build_all_figures.py --output_dir outputs/figs_check
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
for p in (str(SCRIPT_DIR), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import plot_fig2_cross_domain
import plot_fig3_budget_sensitivity
import plot_fig4_spectral_shrinkage
import plot_fig5_synthetic_reconstruction
import plot_fig6_downside_risk
import plot_fig7_cost_sensitivity


def main() -> None:
    parser = argparse.ArgumentParser(description="Build HS-DRAD Publication Figures 2-7")
    parser.add_argument("--output_dir", type=str, default=None, help="Optional output directory (defaults to figures/).")
    args = parser.parse_args()

    out_dir = None
    if args.output_dir:
        out_dir = Path(args.output_dir)
        if not out_dir.is_absolute():
            out_dir = REPO_ROOT / out_dir

    plot_fig2_cross_domain.build_figure2(out_dir=out_dir)
    plot_fig3_budget_sensitivity.build_figure3(out_dir=out_dir)
    plot_fig4_spectral_shrinkage.build_figure4(out_dir=out_dir)
    plot_fig5_synthetic_reconstruction.build_figure5(out_dir=out_dir)
    plot_fig6_downside_risk.build_figure6(out_dir=out_dir)
    plot_fig7_cost_sensitivity.build_figure7(out_dir=out_dir)
    print("\n[OK] Figures 2-7 generated successfully.")


if __name__ == "__main__":
    main()
