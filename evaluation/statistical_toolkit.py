"""Statistical inference toolkit for 17-source paired comparisons and sensitivity audits."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def holm_bonferroni(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni step-down procedure controlling family-wise error rate."""
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=np.float64)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(pvals[idx]) * float(m - rank))
        prev = max(prev, val)
        adj[idx] = prev
    return [float(x) for x in adj]


def compute_paired_statistics(
    cand_vec: np.ndarray,
    base_vec: np.ndarray,
    baseline_name: str,
    n_resamples: int = 10000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Compute paired t-test, Wilcoxon-Pratt test, Cohen's d_z, and 95% BCa CI."""
    diff = np.asarray(cand_vec, dtype=np.float64) - np.asarray(base_vec, dtype=np.float64)
    n = len(diff)
    mean_cand = float(np.mean(cand_vec))
    mean_base = float(np.mean(base_vec))
    mean_d = float(np.mean(diff))
    sd_d = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    se_d = sd_d / float(np.sqrt(max(n, 1)))
    dz = mean_d / sd_d if sd_d > 1e-12 else 0.0

    t_stat, p_t = stats.ttest_rel(cand_vec, base_vec)
    try:
        w_stat, p_w = stats.wilcoxon(diff, zero_method="pratt")
    except Exception:
        w_stat, p_w = 0.0, 1.0

    t_crit = float(stats.t.ppf(0.975, df=max(n - 1, 1)))
    t95_lo = mean_d - t_crit * se_d
    t95_hi = mean_d + t_crit * se_d

    if float(np.ptp(diff)) <= 1e-12:
        bca_lo, bca_hi = mean_d, mean_d
    else:
        try:
            boot_res = stats.bootstrap(
                (diff,),
                np.mean,
                n_resamples=n_resamples,
                confidence_level=0.95,
                method="BCa",
                random_state=seed,
            )
            bca_lo = float(boot_res.confidence_interval.low)
            bca_hi = float(boot_res.confidence_interval.high)
        except Exception:
            bca_lo, bca_hi = t95_lo, t95_hi

    wins = int(np.sum(diff > 0.01))
    ties = int(np.sum(np.abs(diff) <= 0.01))
    losses = int(np.sum(diff < -0.01))

    return {
        "baseline": baseline_name,
        "n_sources": int(n),
        "mean_cand_pp": mean_cand,
        "mean_base_pp": mean_base,
        "mean_diff_pp": mean_d,
        "sd_diff_pp": sd_d,
        "se_diff_pp": se_d,
        "cohens_dz": float(dz),
        "t_stat": float(t_stat),
        "p_t_two_sided": float(p_t),
        "w_pratt_stat": float(w_stat),
        "p_wilcoxon_pratt": float(p_w),
        "t95_low_pp": t95_lo,
        "t95_high_pp": t95_hi,
        "bca95_low_pp": bca_lo,
        "bca95_high_pp": bca_hi,
        "wins": wins,
        "ties": ties,
        "losses": losses,
    }


def evaluate_source_comparisons(
    df_src: pd.DataFrame,
    cand_method: str = "candidate_neon",
    baselines: list[str] | None = None,
    metric_col: str = "delta_BA_pp",
    exclude_datasets: tuple[str, ...] = (),
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run paired comparisons across physical acquisition sources with Holm correction."""
    if baselines is None:
        baselines = [
            "almeida_copa25_ltt_heuristic",
            "iso_cal_bayes",
            "simple_bayes_bin_psafe",
            "sun_icml24_cs",
        ]

    sub = df_src.copy()
    if exclude_datasets:
        sub = sub[~sub["dataset"].isin(exclude_datasets)].copy()

    piv = sub.pivot(index="physical_source_id", columns="method", values=metric_col)
    cand_vec = piv[cand_method].to_numpy(dtype=np.float64)

    rows = []
    for base in baselines:
        base_vec = piv[base].to_numpy(dtype=np.float64)
        rows.append(compute_paired_statistics(cand_vec, base_vec, base))

    df_stats = pd.DataFrame(rows)
    df_stats["p_holm_t"] = holm_bonferroni(df_stats["p_t_two_sided"].tolist())
    df_stats["p_holm_wilcoxon"] = holm_bonferroni(df_stats["p_wilcoxon_pratt"].tolist())

    summary = {
        "n_sources": int(len(piv)),
        "cand_macro_mean_pp": float(np.mean(cand_vec)),
    }
    return df_stats, summary
