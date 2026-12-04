"""Reproduce all confirmatory and sensitivity statistical analyses from frozen results."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.metrics_integrity import aggregate_source17_level
from evaluation.statistical_toolkit import evaluate_source_comparisons


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify manuscript statistical findings from frozen results.")
    parser.add_argument("--output_dir", type=str, default=None, help="Optional directory to write summary CSVs.")
    args = parser.parse_args()

    df_src = pd.read_csv(REPO_ROOT / "results" / "aggregated" / "05_PHYSICAL_SOURCE_RESULTS.csv")
    df_master = pd.read_csv(REPO_ROOT / "results" / "raw" / "03_MATCHED_MASTER_RESULTS.csv")
    df_master_norm = df_master.rename(
        columns={
            "adapted_BA": "ba_pp",
            "delta_BA": "delta_ba_pp",
            "adapted_FPR": "fpr_pp",
            "adapted_FNR": "fnr_pp",
            "adapted_operational_loss": "lop_pp",
            "delta_operational_loss": "delta_lop_pp",
            "adaptation_indicator": "adapted",
            "actual_reviews": "reviews",
        }
    )
    df_paired11f = pd.read_csv(REPO_ROOT / "results" / "aggregated" / "fig6_strict_paired_table11f.csv")

    print("=== 1. Hierarchical Main Aggregation (B=16, c=1.0, 17 Sources / 156 Entities / 1,872 Runs) ===")
    agg17 = aggregate_source17_level(df_master_norm)
    print(
        agg17[
            [
                "method",
                "n_sources",
                "src17_delta_ba_pp",
                "src17_delta_lop_pp",
                "src17_macro_harm_pct",
                "pooled_delta_ba_pp",
                "pooled_run_harm_pct",
                "pooled_cvar10_pp",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )

    print("\n=== 2. Primary 17-Source Paired Tests (df=16, Holm K=4) ===")
    st17, sum17 = evaluate_source_comparisons(df_src, cand_method="candidate_neon")
    print(f"HS-DRAD 17-source macro Delta BA: {sum17['cand_macro_mean_pp']:+.4f} pp (displayed as +5.31 pp)")
    print(
        st17[
            ["baseline", "mean_diff_pp", "t_stat", "p_t_two_sided", "p_holm_t", "p_wilcoxon_pratt", "bca95_low_pp", "bca95_high_pp", "wins", "ties", "losses"]
        ]
        .round(4)
        .to_string(index=False)
    )

    print("\n=== 3. Non-PAMAP2 13-Source Sensitivity Family (df=12, Holm K=4) ===")
    st13, sum13 = evaluate_source_comparisons(df_src, cand_method="candidate_neon", exclude_datasets=("PAMAP2",))
    print(f"HS-DRAD 13-source macro Delta BA: {sum13['cand_macro_mean_pp']:+.4f} pp")
    print(
        st13[["baseline", "mean_diff_pp", "p_t_two_sided", "p_holm_t", "p_wilcoxon_pratt", "wins", "ties", "losses"]]
        .round(4)
        .to_string(index=False)
    )

    print("\n=== 4. Paired Downside-Risk Ablation (B=16, m=6 Holm Family) ===")
    sub16 = df_paired11f[df_paired11f["budget"] == 16]
    print(
        sub16[["metric", "downside_val", "neutral_val", "diff_val", "t_stat_df16", "p_raw", "p_holm_m6", "cvar10_down", "cvar10_neut"]]
        .round(4)
        .to_string(index=False)
    )

    if args.output_dir:
        out_dir = Path(args.output_dir)
        if not out_dir.is_absolute():
            out_dir = REPO_ROOT / out_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        agg17.to_csv(out_dir / "hierarchical_summary.csv", index=False)
        st17.to_csv(out_dir / "paired_stats_17src.csv", index=False)
        st13.to_csv(out_dir / "paired_stats_13src.csv", index=False)


if __name__ == "__main__":
    main()
