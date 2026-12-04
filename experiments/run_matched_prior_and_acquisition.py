"""Matched-prior spectral shrinkage and acquisition-policy comparison experiments."""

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
from evaluation.metrics_integrity import compute_run_metrics_from_raw
from evaluation.splits import build_feedback_eval_split, load_manifest, spawn_entity_seeds
from hs_drad.candidate_neon import (
    CandidateNeonAdaptor,
    HSDRADNeonConfig,
    _fit_null_1d_laplace,
    _fit_single_scale_hkl,
    _sigmoid,
    evaluate_rank_basis,
    matern32_kl_spectrum,
)
from hs_drad.common_math import (
    build_rank_grid,
    clean_scores,
    compute_exact_risk_gains,
    contamination_certified_quantile_transport,
    select_downside_risk_threshold,
)
from scipy.special import logsumexp


def fit_posterior_with_spectrum(
    obs_ranks: np.ndarray,
    obs_labels: np.ndarray,
    eval_ranks: np.ndarray,
    cfg: HSDRADNeonConfig,
    spec: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, float]:
    k_dim = cfg.k_dim
    y_arr = np.asarray(obs_labels, dtype=np.float64)
    w_arr = np.ones(len(y_arr), dtype=np.float64)
    Phi_obs = evaluate_rank_basis(obs_ranks, k_dim=k_dim, basis_type=cfg.basis_type)
    Phi_eval = evaluate_rank_basis(eval_ranks, k_dim=k_dim, basis_type=cfg.basis_type)

    b0_hat, h0_null, lml0 = _fit_null_1d_laplace(y_arr, w_arr, cfg.sigma0)
    b0_vec = np.zeros(k_dim, dtype=np.float64)
    b0_vec[0] = b0_hat
    lmls, fits, hf_list = [], [], []
    beta_warm = b0_vec.copy()

    for idx_s, tau_s in enumerate(cfg.taus):
        if tau_s <= 1e-9:
            lmls.append(lml0)
            L0 = np.zeros((k_dim, k_dim), dtype=np.float64)
            L0[0, 0] = 1.0 / np.sqrt(max(h0_null, 1e-8))
            fits.append((tau_s, b0_vec, L0))
            hf_list.append(0.0)
        else:
            mu1 = float(cfg.mu1_by_scale[idx_s]) if idx_s < len(cfg.mu1_by_scale) else 0.0
            b_hat, H_inv, L_cov, lml_t = _fit_single_scale_hkl(
                Phi_obs, y_arr, w_arr, cfg.sigma0, tau_s, spec, mu1=mu1, beta_init=beta_warm, max_iters=14, compute_lml=True
            )
            beta_warm = b_hat
            lmls.append(lml_t)
            fits.append((tau_s, b_hat, L_cov))
            hf_list.append(float(np.sum(b_hat[4:] ** 2 + np.diag(H_inv)[4:])))

    log_post = np.log(np.maximum(np.asarray(cfg.pis), 1e-12)) + np.asarray(lmls)
    w_scales = np.exp(log_post - logsumexp(log_post))
    w_scales /= float(np.sum(w_scales))
    hf_energy = float(np.sum(w_scales * np.asarray(hf_list)))

    counts = np.floor(w_scales * cfg.n_mc).astype(int)
    rem = cfg.n_mc - int(np.sum(counts))
    if rem > 0:
        counts[np.argsort((w_scales * cfg.n_mc) - counts)[::-1][:rem]] += 1

    draws_list = []
    for idx_s, (tau_s, b_hat, L_cov) in enumerate(fits):
        c_i = int(counts[idx_s])
        if c_i <= 0:
            continue
        if tau_s <= 1e-9:
            b0_s = b_hat[0] + float(L_cov[0, 0]) * rng.standard_normal(c_i)
            draws_list.append(np.repeat(_sigmoid(b0_s)[:, None], len(eval_ranks), axis=1))
        else:
            betas = b_hat[None, :] + rng.standard_normal((c_i, k_dim)) @ L_cov.T
            draws_list.append(_sigmoid(betas @ Phi_eval.T))
    draws = np.vstack(draws_list)
    return draws, np.mean(draws, axis=0), hf_energy


def run_matched_prior(budget: int, smoke: bool, out_dir: Path) -> None:
    manifest = load_manifest(REPO_ROOT)
    sub = manifest[~manifest["is_control"]].copy()
    if smoke:
        sub = sub.head(3).copy()
    n_runs = 2 if smoke else 12
    seed_map = spawn_entity_seeds(manifest, master_seed=2026)

    cfg = HSDRADNeonConfig()
    spec_mat = matern32_kl_spectrum(cfg.k_dim, cfg.ell)
    spec_flat_tot = np.full_like(spec_mat, float(np.sum(spec_mat)) / len(spec_mat))
    spec_flat_1st = np.ones_like(spec_mat)
    priors = [("matern32", spec_mat), ("flat_matched_total", spec_flat_tot), ("flat_matched_1st", spec_flat_1st)]

    rows = []
    for _, erow in sub.iterrows():
        eid = str(erow["entity_id"])
        data = np.load(REPO_ROOT / str(erow["cache_file"]), allow_pickle=False)
        s_src = clean_scores(data["s_src"])
        tau_s = float(np.quantile(s_src, 0.95))
        e_seed = int(seed_map[eid].generate_state(1)[0])
        child_seeds = np.random.SeedSequence(e_seed).spawn(n_runs)
        for r_idx in range(n_runs):
            rng = np.random.default_rng(child_seeds[r_idx])
            s_feed, y_feed, s_eval, y_eval = build_feedback_eval_split(data, str(erow["split_protocol"]), rng)
            s_feed_c = clean_scores(s_feed)
            grid = build_rank_grid(s_feed_c, tau_s, total_target_bins=cfg.total_target_bins)
            if len(grid.bin_indices) <= 1:
                continue
            q_rng = np.random.default_rng(int(child_seeds[r_idx].generate_state(1)[0]))
            q_idx = q_rng.choice(len(s_feed_c), size=min(budget, len(s_feed_c)), replace=False)
            obs_r = grid.item_ranks[q_idx]
            obs_y = y_feed[q_idx].astype(np.float64)
            obs_s = s_feed_c[q_idx]

            for pname, spec in priors:
                if int(np.sum(obs_y == 1.0)) == 0:
                    tau_nc, mv, _ = contamination_certified_quantile_transport(s_src, s_feed_c, tau_s, obs_s, obs_y)
                    tau_ad = tau_nc if mv else tau_s
                    hf = 0.0
                else:
                    draws, th_mean, hf = fit_posterior_with_spectrum(obs_r, obs_y, grid.bin_ranks, cfg, spec, np.random.default_rng(r_idx + 17))
                    gb, go = compute_exact_risk_gains(draws, grid.bin_weights, grid.anchor_split, 1.0, n_pool=len(s_feed_c))
                    _, tau_ad, _, _ = select_downside_risk_threshold(
                        gb, go, th_mean, grid, tau_s, 1.0,
                        lambda_down=cfg.lambda_down, gamma_op=cfg.gamma_op, op_margin=cfg.op_margin,
                        min_util=cfg.min_util, low_rho_thresh=cfg.low_rho_thresh, low_rho_op_slack=cfg.low_rho_op_slack,
                        gap_weight=cfg.gap_weight,
                    )
                m = compute_run_metrics_from_raw(y_eval, s_eval, tau_ad, tau_s, 1.0, len(q_idx))
                rows.append({"entity_id": eid, "physical_source_id": erow["physical_source_id"], "prior": pname, "budget": budget, "hf_energy": hf, **m})

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / f"matched_prior_b{budget}.csv", index=False)
    print(df.groupby("prior")[["delta_ba_pp", "delta_lop_pp", "harm", "hf_energy"]].mean().round(4))


def run_acquisition_comparison(budget: int, smoke: bool, out_dir: Path) -> None:
    manifest = load_manifest(REPO_ROOT)
    sub = manifest[~manifest["is_control"]].copy()
    if smoke:
        sub = sub.head(3).copy()
    n_runs = 2 if smoke else 12
    seed_map = spawn_entity_seeds(manifest, master_seed=2026)

    policies = {
        "mduq": CandidateNeonAdaptor(cfg=HSDRADNeonConfig(query_mode="mduq")),
        "smw_voi": CandidateNeonAdaptor(cfg=HSDRADNeonConfig(query_mode="smw_voi")),
        "stratified": CandidateNeonAdaptor(cfg=HSDRADNeonConfig(query_mode="stratified")),
    }
    rows = []
    for _, erow in sub.iterrows():
        eid = str(erow["entity_id"])
        data = np.load(REPO_ROOT / str(erow["cache_file"]), allow_pickle=False)
        s_src = clean_scores(data["s_src"])
        tau_s = float(np.quantile(s_src, 0.95))
        e_seed = int(seed_map[eid].generate_state(1)[0])
        child_seeds = np.random.SeedSequence(e_seed).spawn(n_runs)
        for r_idx in range(n_runs):
            rng = np.random.default_rng(child_seeds[r_idx])
            s_feed, y_feed, s_eval, y_eval = build_feedback_eval_split(data, str(erow["split_protocol"]), rng)
            r_seed = int(child_seeds[r_idx].generate_state(1)[0])
            for pol_name, adp in policies.items():
                oracle = BudgetedLabelOracle(scores=s_feed, labels=y_feed.copy(), max_budget=budget)
                res = adp.adapt_pool(s_src, tau_s, s_feed, oracle, cost_ratio=1.0, seed=r_seed)
                m = compute_run_metrics_from_raw(y_eval, s_eval, res.tau_adapted, tau_s, 1.0, oracle.queries_used)
                rows.append({"entity_id": eid, "physical_source_id": erow["physical_source_id"], "policy": pol_name, "active_opp": len(s_feed) > budget, **m})

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / f"acquisition_comparison_b{budget}.csv", index=False)
    print(df.groupby("policy")[["delta_ba_pp", "delta_lop_pp", "harm"]].mean().round(4))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run matched-prior spectral and acquisition comparisons.")
    parser.add_argument("--task", type=str, default="both", choices=["matched_prior", "acquisition", "both"])
    parser.add_argument("--budget", type=int, default=16)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output_dir", type=str, default="outputs/mechanisms")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.task in ("matched_prior", "both"):
        run_matched_prior(args.budget, args.smoke, out_dir)
    if args.task in ("acquisition", "both"):
        run_acquisition_comparison(args.budget, args.smoke, out_dir)


if __name__ == "__main__":
    main()
