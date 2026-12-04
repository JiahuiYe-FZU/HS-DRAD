"""Controlled synthetic conditional-probability reconstruction across 8 regimes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from baselines.interface import BudgetedLabelOracle
from evaluation.metrics_integrity import compute_run_metrics_from_raw
from experiments.run_matched_prior_and_acquisition import fit_posterior_with_spectrum
from hs_drad.candidate_neon import CandidateNeonAdaptor, HSDRADNeonConfig, _sigmoid, matern32_kl_spectrum
from hs_drad.common_math import (
    build_rank_grid,
    compute_exact_risk_gains,
    compute_pool_midranks,
    contamination_certified_quantile_transport,
    select_downside_risk_threshold,
)


def true_p_fn(mech: str, u: np.ndarray) -> np.ndarray:
    if mech == "linear_monotonic":
        return np.clip(0.05 + 0.85 * u, 0.0, 1.0)
    if mech == "nonlinear_monotonic":
        return _sigmoid(12.0 * (u - 0.65))
    if mech == "local_nonmonotonic":
        return np.clip(_sigmoid(10.0 * (u - 0.50)) - 0.30 * np.exp(-(((u - 0.55) / 0.08) ** 2)), 0.01, 0.99)
    if mech == "multimodal":
        return np.clip(
            0.02 + 0.60 * np.exp(-(((u - 0.35) / 0.10) ** 2)) + 0.70 * np.exp(-(((u - 0.85) / 0.08) ** 2)),
            0.01,
            0.99,
        )
    if mech == "flat_null":
        return np.full_like(u, 0.10)
    if mech == "steep_boundary":
        return np.where(u < 0.75, 0.03, 0.75)
    if mech == "low_prevalence":
        return np.clip(0.005 + 0.05 * u, 0.002, 0.99)
    if mech == "covariate_shift":
        return _sigmoid(14.0 * (u - 0.70))
    raise ValueError(f"Unknown mechanism: {mech}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 8-regime controlled synthetic probability reconstruction.")
    parser.add_argument("--n_seeds", type=int, default=20)
    parser.add_argument("--budget", type=int, default=16)
    parser.add_argument("--output_dir", type=str, default="outputs/synthetic")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    mechanisms = [
        "linear_monotonic",
        "nonlinear_monotonic",
        "local_nonmonotonic",
        "multimodal",
        "flat_null",
        "steep_boundary",
        "low_prevalence",
        "covariate_shift",
    ]
    cfg = HSDRADNeonConfig()
    spec_mat = matern32_kl_spectrum(cfg.k_dim, cfg.ell)
    spec_flat = np.full_like(spec_mat, float(np.sum(spec_mat)) / len(spec_mat))
    u_dense = np.linspace(0.01, 0.99, 200)

    summary_rows = []
    curves_payload = {}

    for m_idx, mech in enumerate(mechanisms):
        mat_l1, flt_l1, mat_dba, flt_dba = [], [], [], []
        seed_records = []
        child_seeds = np.random.SeedSequence(20260 + m_idx).spawn(args.n_seeds)

        for s_idx in range(args.n_seeds):
            rng = np.random.default_rng(child_seeds[s_idx])
            n_pool, n_eval = 1000, 2000
            if mech == "covariate_shift":
                s_src = rng.beta(1.5, 3.0, size=1000)
                tau_s = float(np.quantile(s_src, 0.90))
                s_feed = rng.beta(3.0, 1.5, size=n_pool)
                s_eval = rng.beta(3.0, 1.5, size=n_eval)
            else:
                s_src = rng.beta(1.2, 1.2, size=1000)
                tau_s = 0.75
                s_feed = rng.beta(1.2, 1.2, size=n_pool)
                s_eval = rng.beta(1.2, 1.2, size=n_eval)

            u_feed = compute_pool_midranks(s_feed)
            u_eval = compute_pool_midranks(s_eval)
            y_feed = (rng.random(n_pool) < true_p_fn(mech, u_feed)).astype(int)
            y_eval = (rng.random(n_eval) < true_p_fn(mech, u_eval)).astype(int)

            oracle = BudgetedLabelOracle(scores=s_feed, labels=y_feed.copy(), max_budget=args.budget)
            adaptor = CandidateNeonAdaptor()
            grid = build_rank_grid(s_feed, tau_s, total_target_bins=cfg.total_target_bins)
            q_seed = int(child_seeds[s_idx].generate_state(1)[0])
            q_rng = np.random.default_rng(q_seed)

            obs_idx_l, obs_r_l, obs_y_l = [], [], []
            unq_bins = [[int(i) for i in arr] for arr in grid.bin_indices]
            while oracle.remaining_budget > 0 and any(unq_bins):
                pick_idx = adaptor._select_next_query(
                    grid, unq_bins, np.asarray(obs_r_l, dtype=np.float64), np.asarray(obs_y_l, dtype=np.float64),
                    len(obs_idx_l), args.budget, 1.0, "balanced_risk", q_rng,
                )
                if pick_idx < 0:
                    break
                lb = oracle.query(pick_idx, sampling_prob=1.0)
                unq_bins[int(grid.item_to_bin[pick_idx])].remove(pick_idx)
                obs_idx_l.append(pick_idx)
                obs_r_l.append(float(grid.item_ranks[pick_idx]))
                obs_y_l.append(float(lb))

            obs_r = np.asarray(obs_r_l, dtype=np.float64)
            obs_y = np.asarray(obs_y_l, dtype=np.float64)
            obs_s = s_feed[np.asarray(obs_idx_l, dtype=int)]
            n_pos = int(np.sum(obs_y == 1.0))

            eval_all = np.concatenate([u_dense, grid.bin_ranks])
            n_d = len(u_dense)
            draws_m, _, _ = fit_posterior_with_spectrum(obs_r, obs_y, eval_all, cfg, spec_mat, np.random.default_rng(q_seed + 101))
            draws_f, _, _ = fit_posterior_with_spectrum(obs_r, obs_y, eval_all, cfg, spec_flat, np.random.default_rng(q_seed + 101))

            p_true = true_p_fn(mech, u_dense)
            m_mean = np.mean(draws_m[:, :n_d], axis=0)
            f_mean = np.mean(draws_f[:, :n_d], axis=0)
            l1_m = float(np.mean(np.abs(m_mean - p_true)))
            l1_f = float(np.mean(np.abs(f_mean - p_true)))

            if n_pos == 0:
                tau_nc, mv, _ = contamination_certified_quantile_transport(s_src, s_feed, tau_s, obs_s, obs_y)
                tau_m = tau_nc if mv else tau_s
                tau_f = tau_m
            else:
                gb_m, go_m = compute_exact_risk_gains(draws_m[:, n_d:], grid.bin_weights, grid.anchor_split, 1.0)
                _, tau_m, _, _ = select_downside_risk_threshold(
                    gb_m, go_m, np.mean(draws_m[:, n_d:], axis=0), grid, tau_s, 1.0,
                    lambda_down=cfg.lambda_down, gamma_op=cfg.gamma_op, op_margin=cfg.op_margin,
                    min_util=cfg.min_util, low_rho_thresh=cfg.low_rho_thresh, low_rho_op_slack=cfg.low_rho_op_slack,
                    gap_weight=cfg.gap_weight,
                )
                gb_f, go_f = compute_exact_risk_gains(draws_f[:, n_d:], grid.bin_weights, grid.anchor_split, 1.0)
                _, tau_f, _, _ = select_downside_risk_threshold(
                    gb_f, go_f, np.mean(draws_f[:, n_d:], axis=0), grid, tau_s, 1.0,
                    lambda_down=cfg.lambda_down, gamma_op=cfg.gamma_op, op_margin=cfg.op_margin,
                    min_util=cfg.min_util, low_rho_thresh=cfg.low_rho_thresh, low_rho_op_slack=cfg.low_rho_op_slack,
                    gap_weight=cfg.gap_weight,
                )

            mm = compute_run_metrics_from_raw(y_eval, s_eval, tau_m, tau_s, 1.0, args.budget)
            mf = compute_run_metrics_from_raw(y_eval, s_eval, tau_f, tau_s, 1.0, args.budget)
            mat_l1.append(l1_m)
            flt_l1.append(l1_f)
            mat_dba.append(mm["delta_ba_pp"])
            flt_dba.append(mf["delta_ba_pp"])
            seed_records.append(
                {
                    "seed_idx": s_idx,
                    "n_pos": n_pos,
                    "l1_mat": l1_m,
                    "l1_flt": l1_f,
                    "u_dense": u_dense.tolist(),
                    "p_true": p_true.tolist(),
                    "mat_mean": m_mean.tolist(),
                    "mat_lo": np.quantile(draws_m[:, :n_d], 0.025, axis=0).tolist(),
                    "mat_hi": np.quantile(draws_m[:, :n_d], 0.975, axis=0).tolist(),
                    "flt_mean": f_mean.tolist(),
                    "obs_r": obs_r.tolist(),
                    "obs_y": obs_y.tolist(),
                }
            )

        summary_rows.append(
            {
                "mechanism": mech,
                "matern_delta_ba_pp": float(np.mean(mat_dba)),
                "flat_delta_ba_pp": float(np.mean(flt_dba)),
                "matern_l1": float(np.mean(mat_l1)),
                "flat_l1": float(np.mean(flt_l1)),
            }
        )
        pos_recs = [r for r in seed_records if r["n_pos"] > 0]
        pool = pos_recs if pos_recs else seed_records
        pool_sorted = sorted(pool, key=lambda r: r["l1_mat"])
        curves_payload[mech] = pool_sorted[len(pool_sorted) // 2]

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(out_dir / "synthetic_summary.csv", index=False)
    (out_dir / "synthetic_curves.json").write_text(json.dumps(curves_payload), encoding="utf-8")
    print(df_sum.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
