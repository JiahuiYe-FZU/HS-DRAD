"""Shared publication styling and export utilities for HS-DRAD publication figures.

Visual standard:
- White backgrounds, clean Times New Roman serif typography matching Figure 1
  (hs_drad_framework_final.pdf), STIX math rendering.
- Consistent low-saturation semantic palette across the entire manuscript:
    * Deep teal         : HS-DRAD (proposed method)
    * Muted ochre       : Spectral comparison (Flat Matched-Total / Matérn contrast)
    * Subdued blue-gray : Baselines (Almeida-inspired, Isotonic, SimpleBayes, Sun-adapted)
    * Muted red         : Negative transfer / downside risk / harm regions
- Editable vector exports: PDF (TrueType fonttype=42), SVG (editable text fonttype='none'),
  and 600 DPI PNG previews.
"""

from __future__ import annotations

from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# =============================================================================
# Unified Low-Saturation Manuscript Palette
# =============================================================================
PALETTE = {
    # Primary HS-DRAD (Deep Teal)
    "teal": "#0E6B74",
    "teal_dark": "#08474E",
    "teal_mid": "#3E939B",
    "teal_light": "#B8DADF",
    "teal_pale": "#E6F2F3",
    # Spectral Comparisons (Muted Ochre)
    "ochre": "#C28336",
    "ochre_dark": "#8C5819",
    "ochre_light": "#EBD4B3",
    "ochre_pale": "#FBF3E7",
    # Subdued Blue-Gray Baselines (clearly separated luminance & hue-tint)
    "almeida": "#4E6882",      # deep subdued blue-gray
    "isotonic": "#7D90A4",     # mid cool blue-gray
    "simple_bayes": "#A3B1BF", # light steel blue-gray
    "sun": "#7D7482",          # muted slate-taupe
    "flat_1st": "#697B8C",     # subdued blue-gray for Flat (Matched-1st)
    "risk_neutral": "#6B7E91", # subdued blue-gray for Risk-Neutral ablation
    # Negative Transfer / Downside Risk (Muted Red)
    "red": "#B44B4B",
    "red_dark": "#822A2A",
    "red_light": "#E8C5C5",
    "red_pale": "#F8EAEA",
    # Neutrals / Structural
    "ink": "#1C2127",
    "charcoal": "#333A42",
    "muted": "#5C6570",
    "spine": "#6C757E",
    "grid": "#E1E5E9",
    "ref_line": "#7A848E",
    "bg": "#FFFFFF",
    "shade_neutral": "#F4F6F8",
}


def apply_jiis_style() -> None:
    """Configure matplotlib rcParams for Springer Nature publication figures."""
    mpl.rcParams.update(
        {
            "figure.facecolor": PALETTE["bg"],
            "axes.facecolor": PALETTE["bg"],
            "savefig.facecolor": PALETTE["bg"],
            "savefig.edgecolor": "none",
            # Typography matching Figure 1 (Times New Roman + STIX math)
            "font.family": "serif",
            "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8.5,
            "axes.titlesize": 9.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.5,
            "axes.labelcolor": PALETTE["ink"],
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "xtick.color": PALETTE["charcoal"],
            "ytick.color": PALETTE["charcoal"],
            "legend.fontsize": 7.8,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#D5DBE0",
            "legend.framealpha": 0.96,
            # Clean spines & restrained gridlines
            "axes.edgecolor": PALETTE["spine"],
            "axes.linewidth": 0.70,
            "axes.grid": False,
            "grid.color": PALETTE["grid"],
            "grid.linewidth": 0.55,
            "grid.linestyle": "--",
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "xtick.direction": "out",
            "ytick.direction": "out",
            # Vector font editability
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def style_axes(ax: plt.Axes, grid_axis: str = "y", hide_top_right: bool = True) -> None:
    """Apply clean publication axis framing and restrained gridlines."""
    if hide_top_right:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    for sp in ax.spines.values():
        sp.set_color(PALETTE["spine"])
        sp.set_linewidth(0.70)
    if grid_axis in ("x", "y", "both"):
        ax.grid(True, axis=grid_axis, color=PALETTE["grid"], linestyle="--", linewidth=0.55, zorder=0)
        ax.set_axisbelow(True)


def add_panel_label(ax: plt.Axes, label: str, x: float = -0.11, y: float = 1.06) -> None:
    """Add consistent bold panel label such as '(a)' at top-left of axes."""
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        fontsize=9.5,
        fontweight="bold",
        color=PALETTE["ink"],
        va="bottom",
        ha="left",
    )


def make_diverging_red_teal_cmap() -> LinearSegmentedColormap:
    """Muted red (negative transfer) -> pure white (0) -> deep teal (positive gain)."""
    return LinearSegmentedColormap.from_list(
        "muted_red_white_teal",
        [
            (0.00, "#9E3535"),
            (0.28, "#D48888"),
            (0.45, "#F2DADA"),
            (0.50, "#FFFFFF"),
            (0.56, "#DDEEEF"),
            (0.76, "#5CA3AA"),
            (1.00, "#0E6B74"),
        ],
    )


def save_publication_figure(fig: plt.Figure, out_dir: Path, stem: str, dpi: int = 600) -> dict[str, Path]:
    """Export editable PDF, editable SVG, and 600 DPI PNG preview."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "pdf": out_dir / f"{stem}.pdf",
        "svg": out_dir / f"{stem}.svg",
        "png": out_dir / f"{stem}.png",
    }
    fig.savefig(paths["pdf"], format="pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(paths["svg"], format="svg", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(paths["png"], format="png", dpi=dpi, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"[SAVED] {stem} -> PDF, SVG, PNG ({dpi} dpi)")
    return paths
