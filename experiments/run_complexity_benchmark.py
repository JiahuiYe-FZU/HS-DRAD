"""Component-level runtime breakdown and empirical scaling benchmark for HS-DRAD."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from baselines.interface import BudgetedLabelOracle
from evaluation.splits import build_feedback_eval_split, load_manifest
from hs_drad.ablations_neon import AblSMWVoIQueryAdaptor
from hs_drad.candidate_neon import CandidateNeonAdaptor, fit_hsdrad_posterior
from hs_drad.common_math import (
    build_rank_grid,
    clean_scores,
    compute_exact_risk_gains,
    contamination_certified_quantile_transport,
    select_downside_risk_threshold,
)


def _timed_adapt_once(
    adaptor: CandidateNeonAdaptor,
    source_scores: np.ndarray,
    tau_source: float,
    unlabeled_scores: np.ndarray,
    oracle: BudgetedLabelOracle,
    cost_ratio: float = 1.0,
    seed: int = 42,
) -> dict[str, float]:
    t_total0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    t0 = time.perf_counter()
    s_src = clean_scores(source_scores)
    s_u = clean_scores(unlabeled_scores)
    tau_s = float(tau_source)
    n_u = len(s_u)
    grid = build_rank_grid(s_u, tau_s, total_target_bins=adaptor.cfg.total_target_bins)
    rank_grid_ms = (time.perf_counter() - t0) * 1000.0

    if n_u <= 2 or float(np.ptp(s_u)) <= 1e-12 or len(grid.bin_indices) <= 1:
        return {"rank_grid_ms": rank_grid_ms, "query_ms": 0.0, "posterior_ms": 0.0, "decision_ms": 0.0, "ccnqt_ms": 0.0, "total_ms": (time.perf_counter() - t_total0) * 1000.0}

    t_q0 = time.perf_counter()
    obs_indices, obs_ranks_l, obs_labels_l = [], [], []
    total_budget = oracle.remaining_budget
    if oracle.remaining_budget >= n_u:
        for ii in rng.permutation(n_u):
            if oracle.remaining_budget <= 0:
                break
            ii_int = int(ii)
            lb = oracle.query(ii_int, sampling_prob=1.0)
            obs_indices.append(ii_int)
            obs_ranks_l.append(float(grid.item_ranks[ii_int]))
            obs_labels_l.append(float(lb))
    else:
        unq_bins = [[int(i) for i in arr if not oracle.has_queried(int(i))] for arr in grid.bin_indices]
        while oracle.remaining_budget > 0 and any(unq_bins):
            pick_idx = adaptor._select_next_query(
                grid, unq_bins, np.asarray(obs_ranks_l, dtype=np.float64), np.asarray(obs_labels_l, dtype=np.float64),
                len(obs_indices), max(total_budget, 1), cost_ratio, "balanced_risk", rng,
            )
            if pick_idx < 0:
                break
            lb = oracle.query(pick_idx, sampling_prob=1.0)
            unq_bins[int(grid.item_to_bin[pick_idx])].remove(pick_idx)
            obs_indices.append(pick_idx)
            obs_ranks_l.append(float(grid.item_ranks[pick_idx]))
            obs_labels_l.append(float(lb))
    query_ms = (time.perf_counter() - t_q0) * 1000.0

    obs_r = np.asarray(obs_ranks_l, dtype=np.float64)
    obs_y = np.asarray(obs_labels_l, dtype=np.float64)
    obs_s = s_u[np.asarray(obs_indices, dtype=int)] if obs_indices else np.empty(0, dtype=np.float64)
    posterior_ms = decision_ms = ccnqt_ms = 0.0

    if int(np.sum(obs_y == 1.0)) == 0:
        t_c0 = time.perf_counter()
        contamination_certified_quantile_transport(s_src, s_u, tau_s, obs_s, obs_y)
        ccnqt_ms = (time.perf_counter() - t_c0) * 1000.0
    else:
        t_p0 = time.perf_counter()
        theta_draws, theta_mean, _ = fit_hsdrad_posterior(obs_r, obs_y, grid.bin_ranks, adaptor.cfg, rng=rng)
        posterior_ms = (time.perf_counter() - t_p0) * 1000.0

        t_d0 = time.perf_counter()
        gain_bal, gain_op = compute_exact_risk_gains(
            theta_draws, grid.bin_weights, grid.anchor_split, cost_ratio, rng=rng, n_pool=n_u,
            dirichlet_max_pool=adaptor.cfg.dirichlet_max_pool, dirichlet_conc=adaptor.cfg.dirichlet_conc,
        )
        select_downside_risk_threshold(
            gain_bal, gain_op, theta_mean, grid, tau_s, cost_ratio,
            lambda_down=adaptor.cfg.lambda_down, gamma_op=adaptor.cfg.gamma_op, op_margin=adaptor.cfg.op_margin,
            min_util=adaptor.cfg.min_util, low_rho_thresh=adaptor.cfg.low_rho_thresh,
            low_rho_op_slack=adaptor.cfg.low_rho_op_slack, gap_weight=adaptor.cfg.gap_weight,
        )
        decision_ms = (time.perf_counter() - t_d0) * 1000.0

    return {
        "rank_grid_ms": rank_grid_ms,
        "query_ms": query_ms,
        "posterior_ms": posterior_ms,
        "decision_ms": decision_ms,
        "ccnqt_ms": ccnqt_ms,
        "total_ms": (time.perf_counter() - t_total0) * 1000.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark HS-DRAD runtime and scaling.")
    parser.add_argument("--output_dir", type=str, default="outputs/complexity")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    man = load_manifest(REPO_ROOT)
    reps = man.groupby("dataset", sort=True).first().reset_index()
    adaptor = CandidateNeonAdaptor()
    rows = []
    for _, erow in reps.iterrows():
        data = np.load(REPO_ROOT / str(erow["cache_file"]), allow_pickle=False)
        s_src = np.array(data["s_src"], copy=True)
        tau_frozen = float(np.quantile(s_src, 0.95))
        ss = np.random.SeedSequence(2026)
        recs = []
        for cs in ss.spawn(12):
            rng = np.random.default_rng(cs)
            s_feed, y_feed, _, _ = build_feedback_eval_split(data, str(erow["split_protocol"]), rng)
            oracle = BudgetedLabelOracle(scores=s_feed, labels=np.array(y_feed, copy=True), max_budget=16)
            recs.append(_timed_adapt_once(adaptor, s_src, tau_frozen, s_feed, oracle, 1.0, int(cs.generate_state(1)[0])))
        dfr = pd.DataFrame(recs)
        rows.append({"dataset": erow["dataset"], **{c: float(dfr[c].mean()) for c in dfr.columns}})

    df_bd = pd.DataFrame(rows)
    df_bd.to_csv(out_dir / "complexity_dataset_breakdown.csv", index=False)
    print(df_bd.round(4).to_string(index=False))

    # Synthetic scaling N vs M-DUQ / SMW-VoI
    rng = np.random.default_rng(12345)
    mduq_adp = CandidateNeonAdaptor()
    smw_adp = AblSMWVoIQueryAdaptor()
    sc_rows = []
    for n_pool in (50, 200, 1000, 5000):
        n_pos = max(3, int(round(0.15 * n_pool)))
        s_src = rng.normal(0.0, 1.0, 1000)
        s_feed = np.concatenate([rng.normal(0.0, 1.0, n_pool - n_pos), rng.normal(2.0, 1.0, n_pos)])
        y_feed = np.concatenate([np.zeros(n_pool - n_pos, dtype=int), np.ones(n_pos, dtype=int)])
        tau_s = float(np.quantile(s_src, 0.95))
        for mname, adp in (("hs_drad_mduq", mduq_adp), ("abl_smw_voi", smw_adp)):
            ts = []
            for r in range(3):
                t0 = time.perf_counter()
                adp.adapt_pool(s_src, tau_s, s_feed, BudgetedLabelOracle(s_feed, y_feed.copy(), 16), seed=100 + r)
                ts.append((time.perf_counter() - t0) * 1000.0)
            sc_rows.append({"n_pool": n_pool, "method": mname, "mean_ms": float(np.mean(ts))})
    df_sc = pd.DataFrame(sc_rows)
    df_sc.to_csv(out_dir / "complexity_scaling.csv", index=False)
    print("\nScaling benchmark (B=16):")
    print(df_sc.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
