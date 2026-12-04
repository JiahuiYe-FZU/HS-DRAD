"""Figure 3: Four-panel label-budget sensitivity analysis (B in {4, 8, 12, 16, 20}, c = 1.0).

Panels:
  (a) 17-Source Macro Delta BA (pp)
  (b) 13-Source Non-PAMAP2 Macro Delta BA (pp)
  (c) Pooled Run Harm Rate (%, 1,872 runs)
  (d) Pooled Operational Loss Reduction Delta L_op (pp, 156 entities)

Authenticated data source:
  - results/aggregated/07_BUDGET_RESULTS.csv (matched SeedSequence(2026) splits)
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

from pub_style import (
    PALETTE,
    add_panel_label,
    apply_jiis_style,
    save_publication_figure,
    style_axes,
)

OUT_FIG_DIR = ROOT / "figures"
OUT_DATA_DIR = ROOT / "results" / "aggregated"


def build_figure3(out_dir: Path | None = None) -> None:
    apply_jiis_style()

    df_all = pd.read_csv(OUT_DATA_DIR / "07_BUDGET_RESULTS.csv")
    df_b = df_all[df_all["sweep_type"] == "budget"].copy()
    df_b["budget"] = df_b["sweep_param"].astype(int)
    df_b.to_csv(OUT_DATA_DIR / "fig3_budget_sensitivity_data.csv", index=False)

    budgets = [4, 8, 12, 16, 20]
    series_spec = [
        ("candidate_neon", "HS-DRAD (Proposed)", PALETTE["teal"], "-", "o", 2.0, 5.2, 5),
        ("almeida_copa25_ltt_heuristic", "Almeida-inspired", PALETTE["almeida"], "--", "s", 1.35, 4.4, 4),
        ("iso_cal_bayes", "Isotonic Calibration", "#6F8AA3", "-.", "^", 1.40, 4.7, 3),
        ("simple_bayes_bin_psafe", "SimpleBayes", PALETTE["simple_bayes"], ":", "v", 1.45, 4.6, 3),
    ]

    sun_row = df_b[(df_b["method"] == "sun_icml24_cs") & (df_b["budget"] == 16)]

    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.95), sharex=True)
    fig.subplots_adjust(left=0.09, right=0.985, top=0.84, bottom=0.105, wspace=0.24, hspace=0.27)

    panel_specs = [
        (axes[0, 0], "src17_macro_delta_BA", "(a)", r"17-Source Macro $\Delta\mathrm{BA}$ (pp)", r"17-Source $\Delta\mathrm{BA}$ (pp)", (-0.4, 6.2), True),
        (axes[0, 1], "src13_macro_delta_BA", "(b)", r"13-Source Non-PAMAP2 $\Delta\mathrm{BA}$ (pp)", r"13-Source $\Delta\mathrm{BA}$ (pp)", (-0.9, 6.0), True),
        (axes[1, 0], "run_harm_pct", "(c)", r"Pooled Run Harm Rate (%, 1,872 runs)", "Run Harm Rate (%)", (12.5, 28.4), False),
        (axes[1, 1], "pooled_delta_Lop", "(d)", r"Pooled Operational Loss Reduction $\Delta L_{\mathrm{op}}$", r"Pooled $\Delta L_{\mathrm{op}}$ (pp)", (-1.45, 2.05), True),
    ]

    for ax, col, plabel, title, ylabel, ylim, has_zero in panel_specs:
        style_axes(ax, grid_axis="y", hide_top_right=True)
        if has_zero:
            ax.axhline(0.0, color=PALETTE["ref_line"], linestyle="--", linewidth=0.75, zorder=1)

        for mkey, mlabel, color, ls, marker, lw, ms, zo in series_spec:
            sub = df_b[df_b["method"] == mkey].sort_values("budget")
            ax.plot(
                sub["budget"].values,
                sub[col].values,
                color=color,
                linestyle=ls,
                linewidth=lw,
                marker=marker,
                markersize=ms,
                markerfacecolor=color if mkey == "candidate_neon" else "#FFFFFF",
                markeredgecolor=color,
                markeredgewidth=1.15,
                label=mlabel,
                zorder=zo,
            )

        # Single-budget marker for Sun-adapted at B=16 (explicitly not interpolated)
        if len(sun_row) == 1:
            ax.plot(
                [16],
                [float(sun_row[col].iloc[0])],
                linestyle="none",
                marker="D",
                markersize=5.0,
                markerfacecolor="#FFFFFF",
                markeredgecolor=PALETTE["sun"],
                markeredgewidth=1.25,
                label="Sun-adapted ($B=16$ only)",
                zorder=4,
            )

        ax.set_xticks(budgets)
        ax.set_xlim(3.1, 20.9)
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel, fontsize=8.0)
        ax.set_title(title, fontsize=8.4, pad=5.5, color=PALETTE["ink"])
        add_panel_label(ax, plabel, x=-0.16, y=1.055)

    axes[1, 0].set_xlabel(r"Label Query Budget $B$ ($c = 1.0$)", fontsize=8.2)
    axes[1, 1].set_xlabel(r"Label Query Budget $B$ ($c = 1.0$)", fontsize=8.2)

    # Scientifically meaningful, restrained callouts (zero line collisions)
    axes[0, 0].annotate(
        "+4.70 pp at $B=4$\n(exceeds evaluated $B=20$ baselines)",
        xy=(4.15, 4.66),
        xytext=(10.2, 3.92),
        fontsize=6.7,
        color=PALETTE["teal_dark"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=0.75, shrinkA=1, shrinkB=3),
        ha="center",
        va="center",
    )
    axes[0, 1].annotate(
        "+5.01 pp ($B=16$)",
        xy=(16, 5.005),
        xytext=(15.5, 5.50),
        fontsize=6.75,
        color=PALETTE["teal_dark"],
        ha="center",
        va="center",
    )
    axes[1, 0].annotate(
        "Elevated $B=4$ harm\n(22.1% vs. Iso. 15.0%)",
        xy=(4.15, 22.25),
        xytext=(10.4, 26.65),
        fontsize=6.65,
        color=PALETTE["red_dark"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["red"], lw=0.75, shrinkA=1, shrinkB=3),
        ha="center",
        va="center",
    )
    axes[1, 0].annotate(
        "16.7% at $B=20$",
        xy=(19.8, 16.65),
        xytext=(15.8, 13.85),
        fontsize=6.65,
        color=PALETTE["teal_dark"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=0.75, shrinkA=1, shrinkB=3),
        ha="center",
    )
    axes[1, 1].annotate(
        "Isotonic leads $\\Delta L_{\\mathrm{op}}$\n(+1.54 pp at $B=20$)",
        xy=(19.6, 1.545),
        xytext=(9.4, 1.74),
        fontsize=6.65,
        color="#4E6882",
        arrowprops=dict(arrowstyle="->", color="#6F8AA3", lw=0.75, shrinkA=1, shrinkB=3),
        ha="center",
        va="center",
    )
    axes[1, 1].annotate(
        "Sun: −1.12 pp",
        xy=(15.6, -1.122),
        xytext=(11.5, -1.12),
        fontsize=6.65,
        color=PALETTE["sun"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["sun"], lw=0.7, shrinkA=1, shrinkB=3),
        ha="center",
        va="center",
    )

    # Single shared top legend
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.535, 0.985),
        ncol=3,
        fontsize=7.6,
        frameon=True,
        handlelength=2.1,
        columnspacing=1.4,
    )

    save_publication_figure(fig, out_dir or OUT_FIG_DIR, "fig3_budget_sensitivity")


if __name__ == "__main__":
    build_figure3()
