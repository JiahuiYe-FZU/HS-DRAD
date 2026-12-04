"""Optional Figure 7: Asymmetric operational-cost sensitivity (c in {0.2, 0.5, 1.0, 2.0, 5.0}, B = 16).

Panels:
  (a) Pooled Operational Loss Reduction Delta L_op (pp)
  (b) Unweighted Delta BA vs. Cost-Weighted Balanced Risk Reduction Delta R_bal (pp)
  (c) Pooled Lower-Tail Risk CVaR_10 (pp)

Authenticated data sources:
  - results/aggregated/07_COST_RESULTS.csv (matched SeedSequence(2026) splits)
  - results/aggregated/table_cost_sweep.csv (verified candidate_neon pooled_drbal column;
    unverified baseline Delta R_bal at c != 1.0 are explicitly NOT plotted).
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


def build_figure7(out_dir: Path | None = None) -> None:
    apply_jiis_style()

    df_all = pd.read_csv(OUT_DATA_DIR / "07_COST_RESULTS.csv")
    df_c = df_all[df_all["sweep_type"] == "cost_ratio"].copy()
    df_c["cost_ratio"] = df_c["sweep_param"].astype(float)

    # Verified candidate_neon pooled_drbal from table_cost_sweep.csv (parity verified to 6 decimals)
    df_cs = pd.read_csv(OUT_DATA_DIR / "table_cost_sweep.csv")
    df_cn_rbal = df_cs[df_cs["method"] == "candidate_neon"][["cost_ratio", "pooled_drbal"]].copy()
    df_c = df_c.merge(df_cn_rbal.assign(method="candidate_neon"), on=["cost_ratio", "method"], how="left")
    # At c = 1.0, Delta R_bal == Delta BA identically for all methods
    mask_c1 = np.isclose(df_c["cost_ratio"], 1.0)
    df_c.loc[mask_c1, "pooled_drbal"] = df_c.loc[mask_c1, "pooled_delta_BA"]
    df_c.to_csv(OUT_DATA_DIR / "fig7_cost_sensitivity_data.csv", index=False)

    cs = [0.2, 0.5, 1.0, 2.0, 5.0]
    x_idx = np.arange(len(cs))
    x_lbls = ["0.2", "0.5", "1.0", "2.0", "5.0"]

    methods = [
        ("candidate_neon", "HS-DRAD (Proposed)", PALETTE["teal"], "-", "o", 2.0, 5.0, 5),
        ("almeida_copa25_ltt_heuristic", "Almeida-inspired (cost-blind)", PALETTE["almeida"], "--", "s", 1.35, 4.4, 4),
        ("simple_bayes_bin_psafe", "SimpleBayes", PALETTE["simple_bayes"], ":", "v", 1.45, 4.6, 3),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(7.3, 2.95))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.76, bottom=0.19, wspace=0.29)

    # -------------------------------------------------------------------------
    # Panel (a): Pooled Operational Loss Reduction Delta L_op
    # -------------------------------------------------------------------------
    ax = axes[0]
    style_axes(ax, grid_axis="y", hide_top_right=True)
    ax.axvline(2, color=PALETTE["grid"], linestyle="-", linewidth=1.2, zorder=0)
    ax.axhline(0.0, color=PALETTE["ref_line"], linestyle="--", linewidth=0.75, zorder=1)

    for mkey, mlabel, col, ls, mk, lw, ms, zo in methods:
        sub = df_c[df_c["method"] == mkey].sort_values("cost_ratio")
        ax.plot(
            x_idx,
            sub["pooled_delta_Lop"].values,
            color=col,
            linestyle=ls,
            linewidth=lw,
            marker=mk,
            markersize=ms,
            markerfacecolor=col if mkey == "candidate_neon" else "#FFFFFF",
            markeredgecolor=col,
            markeredgewidth=1.15,
            label=mlabel,
            zorder=zo,
        )

    ax.annotate("+14.46", xy=(4, 14.456), xytext=(3.15, 14.9), fontsize=6.8, fontweight="bold", color=PALETTE["teal_dark"])
    ax.annotate("−4.25", xy=(0, -4.254), xytext=(0.45, -5.0), fontsize=6.6, color=PALETTE["almeida"])
    ax.set_xticks(x_idx)
    ax.set_xticklabels(x_lbls)
    ax.set_ylim(-6.5, 17.0)
    ax.set_xlabel(r"FN/FP Cost Ratio $c$", fontsize=8.0)
    ax.set_ylabel(r"Pooled $\Delta L_{\mathrm{op}}$ (pp)", fontsize=8.0)
    ax.set_title(r"Operational Loss Reduction $\Delta L_{\mathrm{op}}$", fontsize=8.2, pad=5.5)
    add_panel_label(ax, "(a)", x=-0.22, y=1.06)

    # -------------------------------------------------------------------------
    # Panel (b): Unweighted Delta BA vs. Verified HS-DRAD Delta R_bal
    # -------------------------------------------------------------------------
    ax = axes[1]
    style_axes(ax, grid_axis="y", hide_top_right=True)
    ax.axvline(2, color=PALETTE["grid"], linestyle="-", linewidth=1.2, zorder=0)
    ax.axhline(0.0, color=PALETTE["ref_line"], linestyle="--", linewidth=0.75, zorder=1)

    for mkey, _, col, ls, mk, lw, ms, zo in methods:
        sub = df_c[df_c["method"] == mkey].sort_values("cost_ratio")
        ax.plot(
            x_idx,
            sub["pooled_delta_BA"].values,
            color=col,
            linestyle=ls,
            linewidth=lw,
            marker=mk,
            markersize=ms,
            markerfacecolor=col if mkey == "candidate_neon" else "#FFFFFF",
            markeredgecolor=col,
            markeredgewidth=1.15,
            zorder=zo,
        )

    # Overlay verified HS-DRAD Delta R_bal (muted ochre)
    sub_cn = df_c[df_c["method"] == "candidate_neon"].sort_values("cost_ratio")
    h_rbal, = ax.plot(
        x_idx,
        sub_cn["pooled_drbal"].values,
        color=PALETTE["ochre"],
        linestyle="-.",
        linewidth=1.8,
        marker="D",
        markersize=4.6,
        markerfacecolor=PALETTE["ochre"],
        markeredgecolor=PALETTE["ochre_dark"],
        markeredgewidth=0.7,
        label=r"HS-DRAD $\Delta R_{\mathrm{bal}}$ (verified)",
        zorder=6,
    )
    ax.text(3.92, 31.8, "+31.86", fontsize=6.8, fontweight="bold", color=PALETTE["ochre_dark"], ha="right", va="bottom")
    ax.text(0.12, 16.0, "+14.85", fontsize=6.7, fontweight="bold", color=PALETTE["ochre_dark"], ha="left")
    ax.text(2.0, -5.6, r"Trades unweighted $\Delta\mathrm{BA}$" "\n" r"for cost-weighted $\Delta R_{\mathrm{bal}}$", fontsize=6.25, color=PALETTE["muted"], ha="center", va="top")

    ax.set_xticks(x_idx)
    ax.set_xticklabels(x_lbls)
    ax.set_ylim(-13.8, 36.8)
    ax.set_xlabel(r"FN/FP Cost Ratio $c$", fontsize=8.0)
    ax.set_ylabel(r"Pooled $\Delta\mathrm{BA}$ or $\Delta R_{\mathrm{bal}}$ (pp)", fontsize=8.0)
    ax.set_title(r"Unweighted $\Delta\mathrm{BA}$ vs. $\Delta R_{\mathrm{bal}}$", fontsize=8.2, pad=5.5)
    add_panel_label(ax, "(b)", x=-0.22, y=1.06)

    # -------------------------------------------------------------------------
    # Panel (c): Pooled Lower-Tail Risk (CVaR_10)
    # -------------------------------------------------------------------------
    ax = axes[2]
    style_axes(ax, grid_axis="y", hide_top_right=True)
    ax.axvline(2, color=PALETTE["grid"], linestyle="-", linewidth=1.2, zorder=0)

    for mkey, _, col, ls, mk, lw, ms, zo in methods:
        sub = df_c[df_c["method"] == mkey].sort_values("cost_ratio")
        ax.plot(
            x_idx,
            sub["cvar10_pp"].values,
            color=col,
            linestyle=ls,
            linewidth=lw,
            marker=mk,
            markersize=ms,
            markerfacecolor=col if mkey == "candidate_neon" else "#FFFFFF",
            markeredgecolor=col,
            markeredgewidth=1.15,
            zorder=zo,
        )

    ax.annotate("Cost-blind\n(−12.23)", xy=(3.5, -12.23), xytext=(3.15, -7.8), fontsize=6.35, color=PALETTE["almeida"], ha="center")
    ax.annotate("−33.12", xy=(4, -33.116), xytext=(2.85, -34.6), fontsize=6.55, color=PALETTE["muted"])
    ax.annotate("−26.50", xy=(4, -26.503), xytext=(3.78, -28.9), fontsize=6.65, fontweight="bold", color=PALETTE["teal_dark"], ha="right", va="center")

    ax.set_xticks(x_idx)
    ax.set_xticklabels(x_lbls)
    ax.set_ylim(-37.0, -4.0)
    ax.set_xlabel(r"FN/FP Cost Ratio $c$", fontsize=8.0)
    ax.set_ylabel(r"Pooled $\mathrm{CVaR}_{10}$ of $\Delta\mathrm{BA}$ (pp)", fontsize=8.0)
    ax.set_title(r"Tail Risk ($\mathrm{CVaR}_{10}$, Unweighted $\Delta\mathrm{BA}$)", fontsize=8.2, pad=5.5)
    add_panel_label(ax, "(c)", x=-0.22, y=1.06)

    # Shared top legend
    handles_a, labels_a = axes[0].get_legend_handles_labels()
    handles = handles_a + [h_rbal]
    labels = labels_a + [r"HS-DRAD $\Delta R_{\mathrm{bal}}$ (verified)"]
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.53, 0.985),
        ncol=2,
        fontsize=7.4,
        frameon=True,
        handlelength=2.0,
        columnspacing=1.5,
    )

    save_publication_figure(fig, out_dir or OUT_FIG_DIR, "fig7_cost_sensitivity")


if __name__ == "__main__":
    build_figure7()
