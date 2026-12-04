"""Strictly paired downside-risk ablation (lambda_down = 1.20 vs 0.0) on identical posterior draws."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from baselines.interface import BudgetedLabelOracle
from evaluation.metrics_integrity import calc_cvar_exact, compute_run_metrics_from_raw
from evaluation.splits import build_feedback_eval_split, load_manifest, spawn_entity_seeds
from evaluation.statistical_toolkit import compute_paired_statistics, holm_bonferroni
from hs_drad.candidate_neon import CandidateNeonAdaptor, fit_hsdrad_posterior
from hs_drad.common_math import (
    build_rank_grid,
    clean_scores,
    compute_exact_risk_gains,
    contamination_certified_quantile_transport,
    select_downside_risk_threshold,
)


def paired_adapt_downside_vs_neutral(
    adaptor: CandidateNeonAdaptor,
    source_scores: np.ndarray,
    tau_source: float,
    unlabeled_scores: np.ndarray,
    oracle: BudgetedLabelOracle,
    cost_ratio: float = 1.0,
    seed: int = 42,
) -> tuple[float, float, str]:
    rng = np.random.default_rng(seed)
    s_src = clean_scores(source_scores)
    s_u = clean_scores(unlabeled_scores)
    tau_s = float(tau_source)
    n_u = len(s_u)

    if n_u <= 2 or float(np.ptp(s_u)) <= 1e-12:
        return tau_s, tau_s, "degenerate_pool"

    grid = build_rank_grid(s_u, tau_s, total_target_bins=adaptor.cfg.total_target_bins)
    if len(grid.bin_indices) <= 1:
        return tau_s, tau_s, "single_bin"

    obs_indices: list[int] = []
    obs_ranks_l: list[float] = []
    obs_labels_l: list[float] = []
    total_budget = oracle.remaining_budget

    if oracle.remaining_budget >= n_u:
        for idx in rng.permutation(n_u):
            if oracle.remaining_budget <= 0:
                break
            ii = int(idx)
            if not oracle.has_queried(ii):
                lb = oracle.query(ii, sampling_prob=1.0)
                obs_indices.append(ii)
                obs_ranks_l.append(float(grid.item_ranks[ii]))
                obs_labels_l.append(float(lb))
    else:
        unq_bins = [[int(i) for i in arr if not oracle.has_queried(int(i))] for arr in grid.bin_indices]
        while oracle.remaining_budget > 0 and any(unq_bins):
            pick_idx = adaptor._select_next_query(
                grid=grid,
                unqueried_per_bin=unq_bins,
                obs_ranks=np.asarray(obs_ranks_l, dtype=np.float64),
                obs_labels=np.asarray(obs_labels_l, dtype=np.float64),
                queries_used=len(obs_indices),
                total_budget=max(total_budget, 1),
                cost_ratio=cost_ratio,
                objective="balanced_risk",
                rng=rng,
            )
            if pick_idx < 0:
                break
            lb = oracle.query(pick_idx, sampling_prob=1.0)
            bid = int(grid.item_to_bin[pick_idx])
            unq_bins[bid].remove(pick_idx)
            obs_indices.append(pick_idx)
            obs_ranks_l.append(float(grid.item_ranks[pick_idx]))
            obs_labels_l.append(float(lb))

    obs_r = np.asarray(obs_ranks_l, dtype=np.float64)
    obs_y = np.asarray(obs_labels_l, dtype=np.float64)
    obs_s = s_u[np.asarray(obs_indices, dtype=int)] if obs_indices else np.empty(0, dtype=np.float64)
    if len(obs_y) == 0:
        return tau_s, tau_s, "zero_budget"

    if int(np.sum(obs_y == 1.0)) == 0:
        tau_nc, moved_nc, _ = contamination_certified_quantile_transport(s_src, s_u, tau_s, obs_s, obs_y)
        tau_ad = tau_nc if moved_nc else tau_s
        return tau_ad, tau_ad, "ccnqt"

    theta_draws, theta_mean, _ = fit_hsdrad_posterior(obs_r, obs_y, grid.bin_ranks, adaptor.cfg, rng=rng)
    gain_bal, gain_op = compute_exact_risk_gains(
        theta_draws,
        grid.bin_weights,
        grid.anchor_split,
        cost_ratio,
        rng=rng,
        n_pool=n_u,
        dirichlet_max_pool=adaptor.cfg.dirichlet_max_pool,
        dirichlet_conc=adaptor.cfg.dirichlet_conc,
    )

    _, tau_down, _, _ = select_downside_risk_threshold(
        gain_bal=gain_bal, gain_op=gain_op, theta_mean=theta_mean, grid=grid, tau_s=tau_s, cost_ratio=cost_ratio,
        objective="balanced_risk", lambda_down=adaptor.cfg.lambda_down, gamma_op=adaptor.cfg.gamma_op,
        op_margin=adaptor.cfg.op_margin, min_util=adaptor.cfg.min_util, low_rho_thresh=adaptor.cfg.low_rho_thresh,
        low_rho_op_slack=adaptor.cfg.low_rho_op_slack, gap_weight=adaptor.cfg.gap_weight,
    )
    _, tau_neut, _, _ = select_downside_risk_threshold(
        gain_bal=gain_bal, gain_op=gain_op, theta_mean=theta_mean, grid=grid, tau_s=tau_s, cost_ratio=cost_ratio,
        objective="balanced_risk", lambda_down=0.0, gamma_op=adaptor.cfg.gamma_op,
        op_margin=adaptor.cfg.op_margin, min_util=adaptor.cfg.min_util, low_rho_thresh=adaptor.cfg.low_rho_thresh,
        low_rho_op_slack=adaptor.cfg.low_rho_op_slack, gap_weight=adaptor.cfg.gap_weight,
    )
    return tau_down, tau_neut, "hsdrad_bayes"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run strictly paired downside-risk ablation.")
    parser.add_argument("--budgets", type=int, nargs="+", default=[16])
    parser.add_argument("--n_runs", type=int, default=12)
    parser.add_argument("--smoke", action="store_true", help="Run only 3 entities x 2 runs for quick check.")
    parser.add_argument("--output_dir", type=str, default="outputs/paired_downside")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest(REPO_ROOT)
    main_man = manifest[~manifest["is_control"]].copy()
    if args.smoke:
        main_man = main_man.head(3).copy()
        n_runs = min(2, args.n_runs)
    else:
        n_runs = args.n_runs

    seed_map = spawn_entity_seeds(manifest, master_seed=2026)
    adaptor = CandidateNeonAdaptor()
    rows = []

    for bud in args.budgets:
        for _, erow in main_man.iterrows():
            eid = str(erow["entity_id"])
            data = np.load(REPO_ROOT / str(erow["cache_file"]), allow_pickle=False)
            s_src = np.array(data["s_src"], copy=True)
            tau_s = float(np.quantile(s_src, 0.95))
            e_seed = int(seed_map[eid].generate_state(1)[0])
            child_seeds = np.random.SeedSequence(e_seed).spawn(n_runs)
            for r_idx in range(n_runs):
                rng = np.random.default_rng(child_seeds[r_idx])
                s_feed, y_feed, s_eval, y_eval = build_feedback_eval_split(data, str(erow["split_protocol"]), rng)
                oracle = BudgetedLabelOracle(scores=s_feed, labels=np.array(y_feed, copy=True), max_budget=bud)
                r_seed = int(child_seeds[r_idx].generate_state(1)[0])
                tau_down, tau_neut, path = paired_adapt_downside_vs_neutral(
                    adaptor, s_src, tau_s, s_feed, oracle, cost_ratio=1.0, seed=r_seed
                )
                m_down = compute_run_metrics_from_raw(y_eval, s_eval, tau_down, tau_s, 1.0, oracle.queries_used)
                m_neut = compute_run_metrics_from_raw(y_eval, s_eval, tau_neut, tau_s, 1.0, oracle.queries_used)
                rows.append(
                    {
                        "budget": bud,
                        "entity_id": eid,
                        "dataset": erow["dataset"],
                        "physical_source_id": erow["physical_source_id"],
                        "run_id": r_idx,
                        "path": path,
                        "down_delta_ba_pp": m_down["delta_ba_pp"],
                        "neut_delta_ba_pp": m_neut["delta_ba_pp"],
                        "down_harm": m_down["harm"],
                        "neut_harm": m_neut["harm"],
                        "down_adapted": m_down["adapted"],
                        "neut_adapted": m_neut["adapted"],
                        "down_delta_lop_pp": m_down["delta_lop_pp"],
                        "neut_delta_lop_pp": m_neut["delta_lop_pp"],
                    }
                )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "paired_downside_runs.csv", index=False)
    for bud, g in df.groupby("budget"):
        print(
            f"[Budget B={bud}] runs={len(g)} | Downside dBA={g['down_delta_ba_pp'].mean():+.3f} pp, "
            f"Harm={g['down_harm'].mean()*100:.2f}%, Abstain={(1-g['down_adapted'].mean())*100:.2f}% | "
            f"Neutral dBA={g['neut_delta_ba_pp'].mean():+.3f} pp, Harm={g['neut_harm'].mean()*100:.2f}%"
        )
        if g["physical_source_id"].nunique() >= 3:
            src_g = g.groupby("physical_source_id")[["down_harm", "neut_harm", "down_delta_ba_pp", "neut_delta_ba_pp"]].mean()
            st_h = compute_paired_statistics(src_g["down_harm"].to_numpy() * 100.0, src_g["neut_harm"].to_numpy() * 100.0, "harm")
            print(f"  Source-macro harm diff: {st_h['mean_diff_pp']:+.2f} pp (p_raw={st_h['p_t_two_sided']:.4f})")


if __name__ == "__main__":
    main()
