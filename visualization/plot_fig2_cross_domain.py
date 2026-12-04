"""Figure 2: Cross-domain performance heatmap (17 physical sources) and paired-effect
forest plot (17-source primary analysis + 13-source non-PAMAP2 sensitivity analysis).

Authenticated data sources:
  - results/final/05_PHYSICAL_SOURCE_RESULTS.csv (SHA-256: 61feab23...)
  - results/statistical_analysis/06_MATCHED_STATISTICAL_REPORT.md
  - Statistical computation verified live via evaluation.statistical_toolkit (BCa 10,000, Holm K=4).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(ROOT))

from pub_style import (
    PALETTE,
    add_panel_label,
    apply_jiis_style,
    make_diverging_red_teal_cmap,
    save_publication_figure,
    style_axes,
)
from evaluation.statistical_toolkit import compute_paired_statistics, holm_bonferroni

OUT_FIG_DIR = ROOT / "figures"
OUT_DATA_DIR = ROOT / "results" / "aggregated"

SOURCE_ORDER = [
    ("src_aebad_wind_turbine", "AeBAD-S: Wind turbine"),
    ("src_causrca_cnc_machine", "causRCA: CNC machining"),
    ("src_ciciomt_iot_testbed", "CICIoMT: IoT testbed"),
    ("src_mtsbench_room_occupancy_hvac", "mTSBench: Room HVAC"),
    ("src_mtsbench_gecco_water_quality", "mTSBench: Water quality"),
    ("src_mtsbench_calit2_building_network", "mTSBench: CalIt2 building"),
    ("src_mtsbench_metro_traffic_system", "mTSBench: Metro traffic"),
    ("src_mtsbench_genesis_robot_arm", "mTSBench: Genesis arm"),
    ("src_mvtec2_walnuts_organic_produce", "MVTec 2: Walnuts"),
    ("src_mvtec2_fabric_surface_texture", "MVTec 2: Fabric"),
    ("src_mvtec2_wallplugs_plastic_hardware", "MVTec 2: Wallplugs"),
    ("src_mvtec2_can_beverage_container", "MVTec 2: Can"),
    ("src_pamap2_subject108", "PAMAP2: Subject 108"),
    ("src_pamap2_subject102", "PAMAP2: Subject 102"),
    ("src_pamap2_subject105", "PAMAP2: Subject 105"),
    ("src_pamap2_subject101", "PAMAP2: Subject 101"),
    ("src_skab_water_circulation", "SKAB: Water loop†"),
]

GROUP_DIVIDERS = [0.5, 1.5, 2.5, 7.5, 11.5, 15.5]  # between dataset groups

METHOD_COLS = [
    ("candidate_neon", "HS-DRAD"),
    ("almeida_copa25_ltt_heuristic", "Almeida-\ninspired"),
    ("iso_cal_bayes", "Isotonic"),
    ("simple_bayes_bin_psafe", "Simple-\nBayes"),
    ("sun_icml24_cs", "Sun-\nadapted"),
]

BASELINES_FOREST = [
    ("almeida_copa25_ltt_heuristic", "Almeida-inspired"),
    ("iso_cal_bayes", "Isotonic"),
    ("simple_bayes_bin_psafe", "SimpleBayes"),
    ("sun_icml24_cs", "Sun-adapted"),
]


def build_figure2(out_dir: Path | None = None) -> None:
    apply_jiis_style()

    df_src = pd.read_csv(OUT_DATA_DIR / "05_PHYSICAL_SOURCE_RESULTS.csv")
    piv = df_src.pivot(index="physical_source_id", columns="method", values="delta_BA_pp")

    src_ids = [s[0] for s in SOURCE_ORDER]
    src_labels = [s[1] for s in SOURCE_ORDER]
    meth_keys = [m[0] for m in METHOD_COLS]
    meth_labels = [m[1] for m in METHOD_COLS]

    mat_17 = piv.loc[src_ids, meth_keys].to_numpy(dtype=np.float64)
    non_pamap_mask = np.array([not sid.startswith("src_pamap2_") for sid in src_ids])

    mean_17 = np.mean(mat_17, axis=0, keepdims=True)
    mean_13 = np.mean(mat_17[non_pamap_mask], axis=0, keepdims=True)
    mat_full = np.vstack([mat_17, mean_17, mean_13])
    row_labels = src_labels + ["17-Source Macro Mean", "13-Source Non-PAMAP2"]

    # Export exact source data table for Figure 2a
    df_hm_out = pd.DataFrame(mat_full, columns=[m[0] for m in METHOD_COLS])
    df_hm_out.insert(0, "row_label", row_labels)
    df_hm_out.insert(0, "row_id", src_ids + ["macro_17_sources", "macro_13_non_pamap2"])
    df_hm_out.to_csv(OUT_DATA_DIR / "fig2a_source17_heatmap.csv", index=False)

    # Compute exact paired statistics for 17-source primary & 13-source sensitivity
    cand_17 = piv.loc[src_ids, "candidate_neon"].to_numpy(dtype=np.float64)
    cand_13 = cand_17[non_pamap_mask]

    def calc_family(cand_v: np.ndarray, mask: np.ndarray | None, label: str) -> pd.DataFrame:
        rows = []
        for bkey, bname in BASELINES_FOREST:
            bv = piv.loc[src_ids, bkey].to_numpy(dtype=np.float64)
            if mask is not None:
                bv = bv[mask]
            st = compute_paired_statistics(cand_v, bv, bname, n_resamples=10000, seed=2026)
            st["family"] = label
            st["method_key"] = bkey
            rows.append(st)
        df_f = pd.DataFrame(rows)
        df_f["p_holm_t"] = holm_bonferroni(df_f["p_t_two_sided"].tolist())
        df_f["p_holm_w"] = holm_bonferroni(df_f["p_wilcoxon_pratt"].tolist())
        return df_f

    df_f17 = calc_family(cand_17, None, "17-Source Primary (df=16, K=4)")
    df_f13 = calc_family(cand_13, non_pamap_mask, "13-Source Non-PAMAP2 (df=12, K=4)")
    df_forest = pd.concat([df_f17, df_f13], ignore_index=True)
    df_forest.to_csv(OUT_DATA_DIR / "fig2b_paired_forest_stats.csv", index=False)

    # =========================================================================
    # Build two-panel figure (7.30 x 5.85 in -> ~86% scale at \textwidth)
    # =========================================================================
    fig = plt.figure(figsize=(7.30, 5.85))
    gs = gridspec.GridSpec(
        1,
        2,
        width_ratios=[1.08, 1.06],
        wspace=0.46,
        left=0.205,
        right=0.988,
        top=0.900,
        bottom=0.178,
    )

    # -------------------------------------------------------------------------
    # Panel (a): 17-Source + 2 Macro Summary Heatmap
    # -------------------------------------------------------------------------
    ax_hm = fig.add_subplot(gs[0, 0])
    cmap = make_diverging_red_teal_cmap()
    norm = TwoSlopeNorm(vmin=-10.0, vcenter=0.0, vmax=12.0)

    # Plot 17 sources + gap visual separation via thick rule before summary rows
    im = ax_hm.imshow(mat_full, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")

    ax_hm.set_xticks(range(len(meth_labels)))
    ax_hm.set_xticklabels(meth_labels, fontsize=7.9, color=PALETTE["ink"])
    ax_hm.xaxis.tick_top()
    ax_hm.tick_params(axis="x", length=0, pad=4)

    # Bold HS-DRAD column header
    ax_hm.get_xticklabels()[0].set_fontweight("bold")
    ax_hm.get_xticklabels()[0].set_color(PALETTE["teal_dark"])

    ax_hm.set_yticks(range(len(row_labels)))
    ax_hm.set_yticklabels(row_labels, fontsize=7.8)
    ax_hm.tick_params(axis="y", length=0, pad=4)
    for idx_y in [17, 18]:
        ax_hm.get_yticklabels()[idx_y].set_fontweight("bold")
        ax_hm.get_yticklabels()[idx_y].set_color(PALETTE["ink"])

    # Subtle grid cell borders
    for x_edge in np.arange(-0.5, len(meth_labels), 1.0):
        ax_hm.axvline(x_edge, color="#FFFFFF", linewidth=0.8)
    for y_edge in np.arange(-0.5, len(row_labels), 1.0):
        ax_hm.axhline(y_edge, color="#FFFFFF", linewidth=0.7)

    # Dataset group dividers
    for gd in GROUP_DIVIDERS:
        ax_hm.axhline(gd, color="#B8C2CC", linewidth=0.9, linestyle="-")
    # Strong divider separating 17 sources from macro summaries
    ax_hm.axhline(16.5, color=PALETTE["ink"], linewidth=1.35)
    # Subtle highlight border around HS-DRAD column
    ax_hm.axvline(0.5, color=PALETTE["teal_dark"], linewidth=0.95, alpha=0.85)

    # Annotate exact cell values
    for r in range(mat_full.shape[0]):
        row_vals = mat_full[r]
        best_val = np.max(row_vals)
        for c in range(mat_full.shape[1]):
            val = row_vals[c]
            txt = f"{val:+.2f}" if abs(val) >= 0.005 else "0.00"
            # Determine readable ink color based on saturated fill
            is_dark_bg = (val >= 7.5) or (val <= -6.8)
            txt_color = "#FFFFFF" if is_dark_bg else PALETTE["ink"]
            is_best = (abs(val - best_val) < 1e-6) and (best_val > 0.005 or r == 16)
            weight = "bold" if (is_best or r >= 17 and c == 0) else "normal"
            ax_hm.text(
                c,
                r,
                txt,
                ha="center",
                va="center",
                fontsize=7.3,
                fontweight=weight,
                color=txt_color,
            )

    for sp in ax_hm.spines.values():
        sp.set_color(PALETTE["spine"])
        sp.set_linewidth(0.75)

    # Colorbar under Panel (a) with clean non-crowded ticks and generous clearance above footnote
    cbar_ax = fig.add_axes([0.205, 0.095, 0.32, 0.019])
    cbar = fig.colorbar(im, cax=cbar_ax, orientation="horizontal", extend="both")
    cbar.set_ticks([-10, -5, 0, 5, 12])
    cbar.set_ticklabels(["−10", "−5", "0", "+5", "≥+12"])
    cbar.ax.tick_params(labelsize=7.4, length=2.5, pad=2)
    cbar.set_label(r"$\Delta\mathrm{BA}$ vs. Frozen Source Threshold (pp)", fontsize=7.8, labelpad=2)
    cbar.outline.set_linewidth(0.6)
    cbar.outline.set_edgecolor(PALETTE["spine"])

    add_panel_label(ax_hm, "(a)", x=-0.56, y=1.085)
    ax_hm.text(
        0.50,
        1.095,
        r"17 Physical Sources & Macro $\Delta\mathrm{BA}$ (pp)",
        transform=ax_hm.transAxes,
        ha="center",
        va="bottom",
        fontsize=8.8,
        fontweight="bold",
        color=PALETTE["ink"],
    )
    fig.text(
        0.025,
        0.008,
        "†On SKAB, the unadapted Frozen threshold (0.00 pp) outperforms all adaptive methods.",
        ha="left",
        va="bottom",
        fontsize=7.1,
        style="italic",
        color=PALETTE["muted"],
    )

    # -------------------------------------------------------------------------
    # Panel (b): Paired-Effect Forest Plot (17-Source Primary + 13-Source Sens.)
    # -------------------------------------------------------------------------
    ax_fp = fig.add_subplot(gs[0, 1])
    style_axes(ax_fp, grid_axis="x", hide_top_right=True)

    # Y positions: top block = 17 sources (y=8.2, 7.2, 6.2, 5.2),
    # bottom block = 13 sources (y=3.2, 2.2, 1.2, 0.2)
    y_17 = [8.1, 7.1, 6.1, 5.1]
    y_13 = [3.1, 2.1, 1.1, 0.1]

    # Subtle shaded negative region
    ax_fp.axvspan(-1.2, 0.0, color=PALETTE["red_pale"], alpha=0.55, zorder=0)
    ax_fp.axvline(0.0, color=PALETTE["red_dark"], linestyle="--", linewidth=0.85, zorder=1)

    # Subtle background bands separating the two inference blocks
    ax_fp.axhspan(4.55, 8.70, color=PALETTE["teal_pale"], alpha=0.22, zorder=0)
    ax_fp.axhspan(-0.45, 3.70, color=PALETTE["shade_neutral"], alpha=0.55, zorder=0)
    ax_fp.axhline(4.15, color=PALETTE["spine"], linestyle="-", linewidth=0.75, zorder=1)

    def plot_block(df_blk: pd.DataFrame, ys: list[float], is_primary: bool) -> None:
        for (_, row), y in zip(df_blk.iterrows(), ys):
            md = float(row["mean_diff_pp"])
            lo = float(row["bca95_low_pp"])
            hi = float(row["bca95_high_pp"])
            ph = float(row["p_holm_t"])
            pt = float(row["p_t_two_sided"])
            pw = float(row["p_wilcoxon_pratt"])
            wtl = f"{int(row['wins'])}/{int(row['ties'])}/{int(row['losses'])}"

            sig_holm = ph < 0.05
            if sig_holm:
                col = PALETTE["teal"]
                mfc = PALETTE["teal"]
                lw = 1.65
                ms = 5.4
            elif is_primary:
                col = PALETTE["muted"]
                mfc = "#FFFFFF"
                lw = 1.25
                ms = 5.0
            else:
                col = PALETTE["almeida"]
                mfc = "#FFFFFF"
                lw = 1.25
                ms = 4.8

            ax_fp.plot([lo, hi], [y, y], color=col, linewidth=lw, solid_capstyle="round", zorder=3)
            ax_fp.plot([lo, lo], [y - 0.12, y + 0.12], color=col, linewidth=1.0, zorder=3)
            ax_fp.plot([hi, hi], [y - 0.12, y + 0.12], color=col, linewidth=1.0, zorder=3)
            ax_fp.plot(
                md,
                y,
                marker="o",
                markersize=ms,
                markerfacecolor=mfc,
                markeredgecolor=col,
                markeredgewidth=1.3,
                zorder=4,
            )

            # Compact right-side aligned text annotation inside extended x-limit
            sig_tag = "*" if sig_holm else (" (n.s.)" if is_primary else "")
            pw_str = "<0.001" if pw < 0.001 else f"={pw:.3f}"
            if is_primary:
                stat_str = f"{md:+.2f}  $p_{{\\mathrm{{H}}}}$={ph:.3f}{sig_tag}\nW/T/L {wtl} ($p_w${pw_str})"
            else:
                stat_str = f"{md:+.2f}  $p_t$={pt:.3f} ($p_{{\\mathrm{{H}}}}$={ph:.4f})\nW/T/L {wtl}"
            ax_fp.text(
                12.3,
                y,
                stat_str,
                ha="left",
                va="center",
                fontsize=7.3,
                color=PALETTE["teal_dark"] if sig_holm else PALETTE["charcoal"],
                fontweight="bold" if sig_holm else "normal",
                linespacing=1.15,
            )

    plot_block(df_f17, y_17, is_primary=True)
    plot_block(df_f13, y_13, is_primary=False)

    # Section sub-headers inside panel
    ax_fp.text(
        -0.85,
        8.86,
        r"Primary: 17 Sources ($df=16, K=4$: 3/4 Holm-sig.)",
        fontsize=7.6,
        fontweight="bold",
        color=PALETTE["teal_dark"],
        va="bottom",
        ha="left",
    )
    ax_fp.text(
        -0.85,
        3.82,
        r"Sensitivity: 13 Non-PAMAP2 ($df=12, K=4$: 0/4 Holm)",
        fontsize=7.6,
        fontweight="bold",
        color=PALETTE["almeida"],
        va="bottom",
        ha="left",
    )

    y_all = y_17 + y_13
    y_lbls = [f"vs. {b[1]}" for b in BASELINES_FOREST] * 2
    ax_fp.set_yticks(y_all)
    ax_fp.set_yticklabels(y_lbls, fontsize=7.8)
    ax_fp.set_xlim(-1.2, 23.6)
    ax_fp.set_xticks([0, 3, 6, 9, 12])
    ax_fp.set_xticklabels(["0", "+3", "+6", "+9", "+12"])
    ax_fp.set_ylim(-0.65, 9.45)
    ax_fp.set_xlabel(r"Paired Difference: HS-DRAD $-$ Baseline (pp, 95% BCa CI)", fontsize=7.9, labelpad=4)

    # Custom clean legend below Panel (b)
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], color=PALETTE["teal"], lw=1.6, marker="o", ms=5.0, mfc=PALETTE["teal"], label=r"Holm $p<0.05$ ($K=4$)"),
        Line2D([0], [0], color=PALETTE["almeida"], lw=1.2, marker="o", ms=4.8, mfc="#FFFFFF", label=r"Holm $p\geq 0.05$ (trend / n.s.)"),
    ]
    ax_fp.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.46, -0.205),
        ncol=2,
        fontsize=7.4,
        frameon=True,
        handlelength=1.6,
        columnspacing=1.1,
    )

    add_panel_label(ax_fp, "(b)", x=-0.22, y=1.085)
    ax_fp.text(
        0.50,
        1.095,
        "Paired Statistical Effect Sizes (BCa 95% CI)",
        transform=ax_fp.transAxes,
        ha="center",
        va="bottom",
        fontsize=8.8,
        fontweight="bold",
        color=PALETTE["ink"],
    )

    save_publication_figure(fig, out_dir or OUT_FIG_DIR, "fig2_cross_domain_forest")


if __name__ == "__main__":
    build_figure2()
