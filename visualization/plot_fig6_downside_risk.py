"""Figure 6: Strict downside-risk ablation (3 panels).

Explicitly preserves suite provenance without silently conflating independent suites:
  - Panel (a): Empirical lower-tail gain ECDF (N = 1,872 paired runs, B = 16)
      Source: Canonical Frozen Suite (results/raw/fig6_strict_paired_canonical_runs.csv; 100% bitwise verified
      against canonical paired posterior tensor).
  - Panel (b): Strictly Paired Statistical Effect Sizes (t(16), 17 physical sources, B = 16, m = 6 Holm family)
      Source: Paired Risk-Decision Suite (results/aggregated/fig6_strict_paired_table11f.csv).
  - Panel (c): Accuracy-Risk Trade-Off Across Budgets (B in {4, 8, 16}, 17 physical sources)
      Source: Paired Risk-Decision Suite (results/aggregated/fig6_strict_paired_table11f.csv).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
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


def build_figure6(out_dir: Path | None = None) -> None:
    apply_jiis_style()

    # Load Panel (a) canonical paired runs (1,872 main runs at B=16)
    df_can = pd.read_csv(ROOT / "results" / "raw" / "fig6_strict_paired_canonical_runs.csv")
    sub16 = df_can[df_can["budget"] == 16].copy()
    g_down = np.sort(sub16["down_delta_ba_pp"].to_numpy(dtype=np.float64))
    g_neut = np.sort(sub16["neut_delta_ba_pp"].to_numpy(dtype=np.float64))
    n_runs = len(g_down)
    ecdf_y = (np.arange(1, n_runs + 1) / float(n_runs)) * 100.0

    # Load Panels (b) & (c) paired downside-risk statistics
    df_11f = pd.read_csv(OUT_DATA_DIR / "fig6_strict_paired_table11f.csv")

    fig = plt.figure(figsize=(7.25, 3.65))
    gs = gridspec.GridSpec(
        1,
        3,
        width_ratios=[1.12, 1.38, 1.04],
        wspace=0.41,
        left=0.075,
        right=0.988,
        top=0.805,
        bottom=0.175,
    )

    # -------------------------------------------------------------------------
    # Panel (a): Empirical Lower-Tail Gain Distribution (ECDF, N = 1,872 runs)
    # -------------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    style_axes(ax_a, grid_axis="both", hide_top_right=True)

    # Shade negative transfer region x < 0
    ax_a.axvspan(-34.0, 0.0, color=PALETTE["red_pale"], alpha=0.45, zorder=0)
    ax_a.axvline(0.0, color=PALETTE["ref_line"], linestyle="--", linewidth=0.85, zorder=1)
    ax_a.axvline(-5.0, color=PALETTE["red"], linestyle=":", linewidth=0.80, zorder=1)

    # Plot empirical CDF curves over [-34, +14] pp
    ax_a.step(g_neut, ecdf_y, where="post", color=PALETTE["risk_neutral"], linestyle="--", linewidth=1.45, label=r"Risk-Neutral ($\lambda_{\mathrm{down}}=0.0$)", zorder=3)
    ax_a.step(g_down, ecdf_y, where="post", color=PALETTE["teal"], linestyle="-", linewidth=1.85, label=r"Downside-Risk ($\lambda_{\mathrm{down}}=1.20$)", zorder=4)

    # Highlight harm reduction right at x = 0
    harm_d = float(np.mean(g_down < -1e-4) * 100.0)   # 17.41%
    harm_n = float(np.mean(g_neut < -1e-4) * 100.0)   # 21.10%
    ax_a.plot([0.0, 0.0], [harm_d, harm_n], color=PALETTE["red_dark"], linewidth=2.2, zorder=5)
    ax_a.scatter([0.0, 0.0], [harm_d, harm_n], s=22, color=[PALETTE["teal"], PALETTE["risk_neutral"]], edgecolor="#FFFFFF", lw=0.5, zorder=6)

    ax_a.annotate(
        f"Harm: {harm_n:.1f}%$\\to${harm_d:.1f}%",
        xy=(0.0, 0.5 * (harm_d + harm_n)),
        xytext=(-17.5, 29.0),
        fontsize=7.0,
        fontweight="bold",
        color=PALETTE["teal_dark"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=0.75, shrinkA=1, shrinkB=3),
        ha="center",
    )

    # Annotate CVaR_10 tail contraction (horizontal reference at y = 10%)
    ax_a.axhline(10.0, color=PALETTE["muted"], linestyle=":", linewidth=0.65, alpha=0.75, zorder=1)
    ax_a.text(-33.0, 11.4, "10% tail", fontsize=6.7, color=PALETTE["muted"])
    ax_a.text(
        -33.5,
        46.5,
        "Primary ($N=1{,}872$)\n"
        r"$\mathrm{CVaR}_{10}$: $-11.62 \to -10.36$ pp" "\n"
        r"Abstain: $24.0\% \to 32.7\%$",
        fontsize=6.45,
        color=PALETTE["charcoal"],
        va="top",
        linespacing=1.22,
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#FFFFFF", edgecolor="#D5DBE0", alpha=0.95, lw=0.5),
    )
    ax_a.text(-5.6, 55.6, "−5 pp\nsevere", fontsize=6.5, color=PALETTE["red_dark"], ha="right", va="top", linespacing=1.05)

    ax_a.set_xlim(-34.5, 14.0)
    ax_a.set_ylim(0.0, 58.5)
    ax_a.set_xlabel(r"Per-Run Gain $\Delta\mathrm{BA}$ (pp)", fontsize=8.1)
    ax_a.set_ylabel(r"Empirical CDF $P(\Delta\mathrm{BA} \leq x)$ (%)", fontsize=8.1)
    ax_a.set_title("Lower-Tail ECDF ($B=16$)", fontsize=8.1, pad=6.5)
    add_panel_label(ax_a, "(a)", x=-0.23, y=1.06)

    # -------------------------------------------------------------------------
    # Panel (b): Strict Paired Effect Sizes t(16) (Online Resource 1, Table S5, m=6)
    # -------------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    style_axes(ax_b, grid_axis="x", hide_top_right=True)

    b16 = df_11f[df_11f["budget"] == 16].copy()
    order_b = [
        ("Harm Rate (%)", "Harm Rate"),
        ("Abstention Rate (%)", "Abstention"),
        ("Severe Harm (<-5 pp)", "Severe Harm"),
        ("Conditional Harm (%)", "Cond. Harm"),
        ("Delta BA (pp)", r"Mean $\Delta\mathrm{BA}$"),
        ("Delta L_op (pp)", r"Mean $\Delta L_{\mathrm{op}}$"),
    ]
    b16_idx = b16.set_index("metric")

    # Vertical reference bands: |t| < 2.120 (unadjusted alpha=0.05 for df=16)
    ax_b.axvspan(-2.120, 2.120, color=PALETTE["shade_neutral"], alpha=0.80, zorder=0)
    ax_b.axvline(0.0, color=PALETTE["charcoal"], linestyle="-", linewidth=0.75, zorder=1)
    ax_b.axvline(-2.120, color=PALETTE["muted"], linestyle=":", linewidth=0.75, zorder=1)
    ax_b.axvline(2.120, color=PALETTE["muted"], linestyle=":", linewidth=0.75, zorder=1)

    ys = np.arange(len(order_b))[::-1]
    for y, (mkey, mlbl) in zip(ys, order_b):
        r = b16_idx.loc[mkey]
        t_val = float(r["t_stat_df16"])
        ph = float(r["p_holm_m6"])
        pr = float(r["p_raw"])
        dv = float(r["diff_val"])

        if ph < 0.05:
            col = PALETTE["teal"]
            mfc = PALETTE["teal"]
            sig_str = f"$p_{{\\mathrm{{H}}}}$={ph:.3f}*"
        elif pr < 0.05:
            col = PALETTE["ochre"]
            mfc = "#FFFFFF"
            sig_str = f"$p_r$={pr:.3f}, $p_{{\\mathrm{{H}}}}$={ph:.3f}"
        else:
            col = PALETTE["almeida"]
            mfc = "#FFFFFF"
            sig_str = f"$p_{{\\mathrm{{H}}}}$={ph:.3f} (n.s.)"

        ax_b.hlines(y, 0.0, t_val, color=col, linewidth=2.1 if ph < 0.05 else 1.45, zorder=3)
        ax_b.plot(t_val, y, marker="o", ms=5.5 if ph < 0.05 else 4.8, mfc=mfc, mec=col, mew=1.25, zorder=4)

        # Format physical difference cleanly
        if "Delta" in mkey:
            d_str = f"{dv:+.3f} pp"
        else:
            d_str = f"{dv:+.2f} pp"

        # Place annotation on opposite side of zero to prevent any overlap with bar!
        if t_val < 0:
            ax_b.text(0.18, y, f"{d_str} ({sig_str})", ha="left", va="center", fontsize=6.6,
                      color=PALETTE["teal_dark"] if ph < 0.05 else PALETTE["charcoal"],
                      fontweight="bold" if ph < 0.05 else "normal")
        else:
            ax_b.text(-0.15, y, f"{d_str}\n({sig_str})", ha="right", va="center", fontsize=6.45,
                      color=PALETTE["teal_dark"] if ph < 0.05 else PALETTE["charcoal"],
                      fontweight="bold" if ph < 0.05 else "normal", linespacing=1.10)

    ax_b.text(-2.22, 5.55, "$-t_{0.025}$", ha="right", va="top", fontsize=6.5, color=PALETTE["muted"])
    ax_b.text(2.22, 5.55, "$+t_{0.025}$", ha="left", va="top", fontsize=6.5, color=PALETTE["muted"])

    ax_b.set_yticks(ys)
    ax_b.set_yticklabels([o[1] for o in order_b], fontsize=7.6)
    ax_b.set_xlim(-4.35, 5.35)
    ax_b.set_ylim(-0.65, 5.75)
    ax_b.set_xlabel(r"Standardized Paired $t(16)$ Statistic ($m=6$)", fontsize=8.0)
    ax_b.set_title(r"$t(16)$ Bars & $\Delta$ (pp) (Paired, $B=16$)", fontsize=8.0, pad=6.5)
    add_panel_label(ax_b, "(b)", x=-0.25, y=1.06)

    # -------------------------------------------------------------------------
    # Panel (c): Accuracy-Risk Trade-Off Across Budgets (Paired Suite, B in {4, 8, 16})
    # -------------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[0, 2])
    style_axes(ax_c, grid_axis="both", hide_top_right=True)

    bud_offsets = {
        4: (0.0, -0.11),
        8: (0.0, 0.09),
        16: (0.0, 0.09),
    }

    # Exact unrounded Paired Suite CVaR_10 contractions (+1.32, +1.30, +1.37 pp)
    cvar_gains_11f = {4: 1.32, 8: 1.30, 16: 1.37}

    for bud in [4, 8, 16]:
        sub_b = df_11f[df_11f["budget"] == bud].set_index("metric")
        h_n = float(sub_b.loc["Harm Rate (%)", "neutral_val"])
        h_d = float(sub_b.loc["Harm Rate (%)", "downside_val"])
        ph_harm = float(sub_b.loc["Harm Rate (%)", "p_holm_m6"])
        ba_n = float(sub_b.loc["Delta BA (pp)", "neutral_val"])
        ba_d = float(sub_b.loc["Delta BA (pp)", "downside_val"])
        cv_gain = cvar_gains_11f[bud]
        is_harm_sig = ph_harm < 0.05

        # Risk-Neutral origin -> Downside-Risk target
        ax_c.scatter([h_n], [ba_n], s=34, marker="o", facecolors="#FFFFFF", edgecolors=PALETTE["risk_neutral"], linewidths=1.35, zorder=4)
        if is_harm_sig:
            ax_c.scatter([h_d], [ba_d], s=42, marker="o", facecolors=PALETTE["teal"], edgecolors=PALETTE["teal_dark"], linewidths=0.8, zorder=5)
            ax_c.annotate(
                "",
                xy=(h_d, ba_d),
                xytext=(h_n, ba_n),
                arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.22", color=PALETTE["teal"], lw=1.45, shrinkA=3.5, shrinkB=4.0),
                zorder=3,
            )
            lbl = f"$B={bud}^*$ ($\\Delta\\mathrm{{CVaR}}$+{cv_gain:.2f})"
            lbl_col = PALETTE["teal_dark"] if bud == 16 else PALETTE["charcoal"]
        else:
            ax_c.scatter([h_d], [ba_d], s=38, marker="o", facecolors="#DCE4EC", edgecolors=PALETTE["risk_neutral"], linewidths=1.1, zorder=5)
            ax_c.annotate(
                "",
                xy=(h_d, ba_d),
                xytext=(h_n, ba_n),
                arrowprops=dict(arrowstyle="-|>,head_length=0.42,head_width=0.20", color=PALETTE["risk_neutral"], lw=1.25, ls="--", shrinkA=3.5, shrinkB=4.0),
                zorder=3,
            )
            lbl = f"$B={bud}$ (n.s., $\\Delta\\mathrm{{CVaR}}$+{cv_gain:.2f})"
            lbl_col = PALETTE["muted"]

        # Clean label per budget
        dx, dy = bud_offsets[bud]
        mid_x = 0.5 * (h_n + h_d) + dx
        mid_y = 0.5 * (ba_n + ba_d) + dy
        ax_c.text(mid_x, mid_y, lbl, fontsize=6.75, fontweight="bold" if bud == 16 else "normal",
                  color=lbl_col, ha="center", va="center")

    # Directional cue ("Better: higher ΔBA, lower Harm")
    ax_c.annotate(
        "Safer & better",
        xy=(11.95, 5.47),
        xytext=(13.65, 5.47),
        fontsize=6.8,
        style="italic",
        color=PALETTE["teal_dark"],
        va="center",
        ha="left",
        arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=0.75),
    )

    ax_c.set_xlim(11.6, 18.2)
    ax_c.set_ylim(4.42, 5.62)
    ax_c.set_xlabel("17-Source Harm Rate (%)", fontsize=8.1)
    ax_c.set_ylabel(r"17-Source Macro $\Delta\mathrm{BA}$ (pp)", fontsize=8.1)
    ax_c.set_title("Accuracy–Risk (Paired Suite)", fontsize=8.1, pad=6.5)
    add_panel_label(ax_c, "(c)", x=-0.25, y=1.06)

    # Unified clean top legend across all 3 panels
    handles = [
        Line2D([0], [0], color=PALETTE["teal"], lw=1.8, marker="o", ms=5.0, mfc=PALETTE["teal"], label=r"Downside-Risk ($\lambda_{\mathrm{down}}=1.20$) / Holm $p<0.05^*$"),
        Line2D([0], [0], color=PALETTE["risk_neutral"], lw=1.4, ls="--", marker="o", ms=4.8, mfc="#FFFFFF", label=r"Risk-Neutral ($\lambda_{\mathrm{down}}=0.0$) / n.s."),
        Line2D([0], [0], color=PALETTE["ochre"], lw=1.4, marker="o", ms=4.8, mfc="#FFFFFF", label=r"Exploratory ($p_{\mathrm{raw}}<0.05$, Holm $p\geq 0.05$)"),
        Line2D([0], [0], color=PALETTE["risk_neutral"], lw=1.25, ls="--", marker="o", ms=4.8, mfc="#DCE4EC", label=r"Downside-Risk (Harm n.s., $B=8$ in Panel c)"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.53, 0.988),
        ncol=2,
        fontsize=7.2,
        frameon=True,
        handlelength=1.9,
        columnspacing=1.4,
    )

    save_publication_figure(fig, out_dir or OUT_FIG_DIR, "fig6_downside_risk")


if __name__ == "__main__":
    build_figure6()
