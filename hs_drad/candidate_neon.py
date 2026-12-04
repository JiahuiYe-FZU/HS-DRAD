"""HS-DRAD: Hilbert-Space Spectral-Shrinkage Downside-Risk Adaptive Decision.

Frozen next-generation anomaly threshold adaptation algorithm (`CandidateNeonAdaptor`)
reference implementation.

Core Mathematical Components:
1. Scale-Invariant Mid-Rank Grid Partitioning aligned cleanly at frozen tau_source.
2. Orthonormal Hilbert-Space Matern-3/2 Neumann Cosine KL Basis on (0, 1) with exact
   spectral eigenvalue decay (eliminating boundary Runge variance explosion of polynomials)
   + Dual-Channel Detector-Orientation Prior (gentle orientation on smooth scales tau in
   {0.6, 1.3}, strictly zero-mean on flexible scales tau in {2.5, 4.5} and null scale tau=0).
3. Unified Scale-Mixture Laplace Inference with Exact Nested Log Marginal Likelihoods
   and Rubin Bayesian Bootstrap over empirical bin weights for tiny pools (n <= 48).
4. Fast O(MK) Marginalized Decision-Boundary Uncertainty Querying (M-DUQ) with deterministic
   balanced midpoint tail-aware pilot scheduling.
5. Exact Rank-Space Integral Risk Decomposition + Cliff-Free Downside-Risk Omega Utility +
   Contamination-Certified Normal Quantile Transport (CCNQT) zero-positive fallback.
6. Strictly Causal E-Process Streaming Engine with zero-mean posterior adaptation, beta-binomial
   tail-exceedance wakeup, nested-null gating, and operational Pareto safeguards.
"""

from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import logsumexp

from hs_drad.common_math import (
    RankBinGrid,
    build_balanced_tail_pilot_bins,
    build_rank_grid,
    clean_scores,
    compute_analytic_risk_gains_and_jacobian,
    compute_exact_risk_gains,
    compute_plugin_risk_gains,
    contamination_certified_quantile_transport,
    gaussian_downside_utility,
    select_downside_risk_threshold,
)
from hs_drad.streaming_neon import StreamingNeonConfig, run_causal_stream_neon
from baselines.interface import (
    AdaptationResult,
    BaseDecisionAdaptor,
    BudgetedLabelOracle,
    StreamResult,
    resolve_action,
)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    zc = np.clip(z, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-zc))


def cosine_kl_basis(u: np.ndarray, k_dim: int = 7) -> np.ndarray:
    """Orthonormal Matern-3/2 Neumann Cosine KL basis on (0, 1), bounded by sqrt(2)."""
    u_arr = np.asarray(u, dtype=np.float64)
    n = len(u_arr)
    Phi = np.empty((n, k_dim), dtype=np.float64)
    Phi[:, 0] = 1.0
    if k_dim > 1:
        ks = np.arange(1, k_dim, dtype=np.float64)[None, :]
        Phi[:, 1:] = -math.sqrt(2.0) * np.cos(math.pi * u_arr[:, None] * ks)
    return Phi


def shifted_legendre_basis(u: np.ndarray, k_dim: int = 7) -> np.ndarray:
    """Orthonormal shifted-Legendre polynomial basis on (0, 1) (retained for basis ablation)."""
    u_arr = np.asarray(u, dtype=np.float64)
    x = 2.0 * u_arr - 1.0
    n = len(x)
    Phi = np.empty((n, k_dim), dtype=np.float64)
    if k_dim >= 1:
        Phi[:, 0] = 1.0
    if k_dim >= 2:
        Phi[:, 1] = x
    for d in range(2, k_dim):
        Phi[:, d] = ((2 * d - 1) * x * Phi[:, d - 1] - (d - 1) * Phi[:, d - 2]) / float(d)
    for d in range(1, k_dim):
        Phi[:, d] *= math.sqrt(2.0 * d + 1.0)
    return Phi


def evaluate_rank_basis(u: np.ndarray, k_dim: int = 7, basis_type: str = "cosine_kl") -> np.ndarray:
    """Dispatch rank-space basis evaluation."""
    if basis_type == "legendre":
        return shifted_legendre_basis(u, k_dim=k_dim)
    return cosine_kl_basis(u, k_dim=k_dim)


def matern32_kl_spectrum(k_dim: int = 7, ell: float = 0.25) -> np.ndarray:
    """Hilbert-space Matern-3/2 spectral eigenvalue decay normalized at k=1."""
    if k_dim <= 1:
        return np.empty(0, dtype=np.float64)
    ks = np.arange(1, k_dim, dtype=np.float64)
    raw = 1.0 / np.square(1.0 + np.square(float(ell) * math.pi * ks))
    return raw / raw[0]


@dataclass
class HSDRADNeonConfig:
    """Hyperparameter specification for HS-DRAD (`CandidateNeonAdaptor`)."""

    k_dim: int = 7
    ell: float = 0.25
    sigma0: float = 2.2
    basis_type: str = "cosine_kl"  # "cosine_kl" | "legendre"
    taus: tuple[float, ...] = (0.0, 0.6, 1.3, 2.5, 4.5)
    pis: tuple[float, ...] = (0.33, 0.19, 0.21, 0.16, 0.11)
    mu1_by_scale: tuple[float, ...] = (0.0, 0.45, 0.65, 0.0, 0.0)
    n_mc: int = 192
    total_target_bins: int = 24
    # Rubin Bayesian bootstrap for tiny pools
    dirichlet_max_pool: int = 48
    dirichlet_conc: float = 0.50
    # Static downside-risk decision parameters
    lambda_down: float = 1.20
    gamma_op: float = 0.90
    op_margin: float = 0.010
    min_util: float = 0.0045
    low_rho_thresh: float = 0.14
    low_rho_op_slack: float = 0.003
    gap_weight: float = 0.50
    use_ccnqt: bool = True
    # Active query parameters
    query_mode: str = "mduq"  # "mduq" | "stratified" | "smw_voi"
    tau_query: float = 2.0
    mu1_query: float = 0.20
    duq_band_var: float = 0.04
    max_voi_candidates: int = 10
    explore_weight: float = 0.008
    # Streaming configuration
    stream_zero_mean: bool = True


def _fit_null_1d_laplace(
    y_obs: np.ndarray,
    w_obs: np.ndarray,
    sigma0: float,
    max_iters: int = 15,
) -> tuple[float, float, float]:
    """Exact 1D Laplace fit for beta_0 ~ N(0, sigma0^2). Returns (beta0, H0, lml0)."""
    inv_var0 = 1.0 / (sigma0 * sigma0)
    beta0 = 0.0
    if len(y_obs) == 0:
        return 0.0, inv_var0, 0.0

    wy_sum = float(np.sum(w_obs * y_obs))
    w_sum = float(np.sum(w_obs))
    for _ in range(max_iters):
        p = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, beta0))))
        grad = wy_sum - w_sum * p - inv_var0 * beta0
        h0 = inv_var0 + w_sum * max(p * (1.0 - p), 1e-8)
        step = grad / h0
        if abs(step) > 2.0:
            step = 2.0 if step > 0 else -2.0
        beta0 += step
        if abs(step) < 1e-7:
            break

    p = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, beta0))))
    w_eff = w_sum * max(p * (1.0 - p), 1e-8)
    h0 = inv_var0 + w_eff
    ll = wy_sum * math.log(max(p, 1e-12)) + (w_sum - wy_sum) * math.log(max(1.0 - p, 1e-12))
    quad = 0.5 * beta0 * beta0 * inv_var0
    logdet = 0.5 * math.log(1.0 + (sigma0 * sigma0) * w_eff)
    return beta0, h0, ll - quad - logdet


def _fit_single_scale_hkl(
    Phi_obs: np.ndarray,
    y_obs: np.ndarray,
    w_obs: np.ndarray,
    sigma0: float,
    tau_scale: float,
    spec: np.ndarray,
    mu1: float = 0.0,
    beta_init: np.ndarray | None = None,
    max_iters: int = 14,
    compute_lml: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Exact KxK Newton-IRLS Laplace fit at spectral scale tau_scale > 0."""
    k_dim = Phi_obs.shape[1]
    prior_var = np.empty(k_dim, dtype=np.float64)
    prior_var[0] = sigma0 * sigma0
    prior_var[1:] = (tau_scale * tau_scale) * spec
    prior_prec = 1.0 / prior_var
    prior_mean = np.zeros(k_dim, dtype=np.float64)
    if k_dim > 1:
        prior_mean[1] = float(mu1)

    if len(y_obs) == 0:
        L_cov0 = np.diag(np.sqrt(prior_var))
        return prior_mean, np.diag(prior_var), L_cov0, 0.0

    beta = beta_init.copy() if beta_init is not None else prior_mean.copy()
    for _ in range(max_iters):
        p = _sigmoid(Phi_obs @ beta)
        W = np.maximum(w_obs * p * (1.0 - p), 1e-8)
        grad = Phi_obs.T @ (w_obs * (y_obs - p)) - prior_prec * (beta - prior_mean)
        H = (Phi_obs.T * W[None, :]) @ Phi_obs
        H.flat[:: k_dim + 1] += prior_prec
        try:
            L = np.linalg.cholesky(H)
            step = np.linalg.solve(L.T, np.linalg.solve(L, grad))
        except np.linalg.LinAlgError:
            H.flat[:: k_dim + 1] += 1e-5
            step = np.linalg.solve(H, grad)
        max_step = float(np.max(np.abs(step)))
        if max_step > 2.0:
            step *= 2.0 / max_step
        beta = beta + step
        if max_step < 1e-6:
            break

    p = _sigmoid(Phi_obs @ beta)
    W = np.maximum(w_obs * p * (1.0 - p), 1e-8)
    F_info = (Phi_obs.T * W[None, :]) @ Phi_obs
    H = F_info.copy()
    H.flat[:: k_dim + 1] += prior_prec

    L = np.linalg.cholesky(H)
    inv_L = np.linalg.solve(L, np.eye(k_dim, dtype=np.float64))
    L_cov = inv_L.T
    H_inv = L_cov @ inv_L

    lml = 0.0
    if compute_lml:
        sqrt_var = np.sqrt(prior_var)
        B_mat = (sqrt_var[:, None] * F_info) * sqrt_var[None, :]
        B_mat.flat[:: k_dim + 1] += 1.0
        L_B = np.linalg.cholesky(B_mat)
        logdet = float(np.sum(np.log(np.diag(L_B))))
        ll = float(
            np.sum(
                w_obs
                * (
                    y_obs * np.log(np.clip(p, 1e-12, 1.0))
                    + (1.0 - y_obs) * np.log(np.clip(1.0 - p, 1e-12, 1.0))
                )
            )
        )
        diff_m = beta - prior_mean
        quad = 0.5 * float(np.sum(prior_prec * (diff_m * diff_m)))
        lml = ll - quad - logdet

    return beta, H_inv, L_cov, lml


def fit_hsdrad_posterior(
    obs_ranks: np.ndarray,
    obs_labels: np.ndarray,
    eval_ranks: np.ndarray,
    cfg: HSDRADNeonConfig,
    rng: np.random.Generator,
    obs_weights: np.ndarray | None = None,
    n_draws: int | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Unified Scale-Mixture Laplace posterior sampling in Hilbert Spectral space."""
    k_dim = cfg.k_dim
    m_eval = len(eval_ranks)
    n_mc = int(n_draws if n_draws is not None else cfg.n_mc)
    y_arr = np.asarray(obs_labels, dtype=np.float64)
    n_obs = len(y_arr)
    w_arr = (
        np.ones(n_obs, dtype=np.float64)
        if obs_weights is None
        else np.clip(np.asarray(obs_weights, dtype=np.float64), 0.05, 10.0)
    )

    spec = matern32_kl_spectrum(k_dim=k_dim, ell=cfg.ell)
    Phi_obs = evaluate_rank_basis(obs_ranks, k_dim=k_dim, basis_type=cfg.basis_type)
    Phi_eval = evaluate_rank_basis(eval_ranks, k_dim=k_dim, basis_type=cfg.basis_type)

    b0_hat, h0_null, lml0 = _fit_null_1d_laplace(y_arr, w_arr, cfg.sigma0)
    b0_vec = np.zeros(k_dim, dtype=np.float64)
    b0_vec[0] = b0_hat

    lmls = []
    fits: list[tuple[float, np.ndarray, np.ndarray]] = []
    beta_warm = b0_vec.copy()

    for idx_s, tau_s in enumerate(cfg.taus):
        if tau_s <= 1e-9:
            lmls.append(lml0)
            L0 = np.zeros((k_dim, k_dim), dtype=np.float64)
            L0[0, 0] = 1.0 / math.sqrt(max(h0_null, 1e-8))
            fits.append((tau_s, b0_vec, L0))
        else:
            mu1 = float(cfg.mu1_by_scale[idx_s]) if idx_s < len(cfg.mu1_by_scale) else 0.0
            b_hat, _, L_cov, lml_t = _fit_single_scale_hkl(
                Phi_obs,
                y_arr,
                w_arr,
                cfg.sigma0,
                tau_s,
                spec,
                mu1=mu1,
                beta_init=beta_warm,
                max_iters=14,
                compute_lml=True,
            )
            beta_warm = b_hat
            lmls.append(lml_t)
            fits.append((tau_s, b_hat, L_cov))

    log_pis = np.log(np.maximum(np.asarray(cfg.pis, dtype=np.float64), 1e-12))
    log_post = log_pis + np.asarray(lmls, dtype=np.float64)
    w_scales = np.exp(log_post - logsumexp(log_post))
    w_scales = w_scales / float(np.sum(w_scales))

    counts = np.floor(w_scales * n_mc).astype(int)
    rem = n_mc - int(np.sum(counts))
    if rem > 0:
        frac = (w_scales * n_mc) - counts
        counts[np.argsort(frac)[::-1][:rem]] += 1

    draws_list: list[np.ndarray] = []
    for idx_s, (tau_s, b_hat, L_cov) in enumerate(fits):
        c_i = int(counts[idx_s])
        if c_i <= 0:
            continue
        if tau_s <= 1e-9:
            sd0 = float(L_cov[0, 0])
            b0_s = b_hat[0] + sd0 * rng.standard_normal(c_i)
            p_s = _sigmoid(b0_s)[:, None]
            draws_list.append(np.repeat(p_s, m_eval, axis=1))
        else:
            Z = rng.standard_normal((c_i, k_dim))
            betas = b_hat[None, :] + Z @ L_cov.T
            draws_list.append(_sigmoid(betas @ Phi_eval.T))

    theta_draws = np.vstack(draws_list)
    theta_mean = np.mean(theta_draws, axis=0)
    rho_null = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, b0_hat))))
    w_null = float(w_scales[0]) if (len(cfg.taus) > 0 and cfg.taus[0] <= 1e-9) else 0.0
    diag = {
        "w_null": w_null,
        "rho_null": float(rho_null),
        "w_scales": [float(x) for x in w_scales],
        "lmls": [float(x) for x in lmls],
    }
    return theta_draws, theta_mean, diag


def _smw_eval_utility(
    eta: np.ndarray,
    sd_bal: np.ndarray,
    grid: RankBinGrid,
    cost_ratio: float,
    objective: str,
    cfg: HSDRADNeonConfig,
    use_precomputed: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[float, int]:
    """Closed-form downside-risk utility inside SMW-VoI inner lookahead (for SMW ablation)."""
    if use_precomputed is not None:
        gb, go = use_precomputed
    else:
        gb, go = compute_plugin_risk_gains(eta, grid.bin_weights, grid.anchor_split, cost_ratio)

    if objective == "operational_cost":
        u_vec = go.copy()
        u_vec[grid.anchor_split] = 0.0
        best_j = int(np.argmax(u_vec))
        return max(0.0, float(u_vec[best_j])), best_j

    down_util = gaussian_downside_utility(gb, sd_bal, lambda_down=cfg.lambda_down)
    c_r = max(float(cost_ratio), 1e-6)
    rho_hat = float(np.clip(np.sum(eta * grid.bin_weights), 0.01, 0.99))
    eta_bal_star = rho_hat / (rho_hat + c_r * (1.0 - rho_hat))
    p_op_star = 1.0 / (1.0 + c_r)
    chi2_div = (max(0.0, p_op_star - eta_bal_star) ** 2) / max(eta_bal_star * (1.0 - eta_bal_star), 0.015)
    gamma_eff = float(np.clip(cfg.gamma_op * chi2_div, 0.0, 1.50))

    u_vec = down_util - gamma_eff * np.maximum(0.0, -go - cfg.op_margin)
    if cfg.gamma_op > 0.0 and rho_hat < cfg.low_rho_thresh:
        u_vec = np.where(go < -cfg.low_rho_op_slack, -1e18, u_vec)
    u_vec[grid.anchor_split] = 0.0
    best_j = int(np.argmax(u_vec))
    return max(0.0, float(u_vec[best_j])), best_j


class CandidateNeonAdaptor(BaseDecisionAdaptor):
    """HS-DRAD Next-Generation Anomaly Decision Threshold Adaptor (`CandidateNeonAdaptor`)."""

    name: str = "candidate_neon"
    version: str = "10B-HS-DRAD-v1.0"

    def __init__(
        self,
        cfg: HSDRADNeonConfig | None = None,
        stream_cfg: StreamingNeonConfig | None = None,
    ) -> None:
        self.cfg = cfg or HSDRADNeonConfig()
        self.stream_cfg = stream_cfg or StreamingNeonConfig(
            wakeup_log_e_thresh=6.0,
            w_null_gate_stream=0.30,
            low_rho_thresh_stream=0.22,
            low_rho_op_slack_stream=0.0,
            low_rho_op_prob_min_stream=0.65,
            low_rho_op_prob_tol_stream=0.002,
            op_floor_stream=0.0,
            lambda_down_stream=1.25,
            gamma_op_stream=1.60,
            op_margin_stream=0.002,
            min_util_stream=0.006,
            gap_weight_stream=0.65,
        )

    def _select_next_query(
        self,
        grid: RankBinGrid,
        unqueried_per_bin: list[list[int]],
        obs_ranks: np.ndarray,
        obs_labels: np.ndarray,
        queries_used: int,
        total_budget: int,
        cost_ratio: float,
        objective: str,
        rng: np.random.Generator,
    ) -> int:
        active_bins = [b for b, arr in enumerate(unqueried_per_bin) if len(arr) > 0]
        if not active_bins:
            return -1

        m_bins = len(grid.bin_indices)
        if self.cfg.query_mode == "stratified":
            sched = build_balanced_tail_pilot_bins(m_bins, total_budget, grid.anchor_split)
            pref_bin = sched[queries_used] if queries_used < len(sched) else active_bins[-1]
            pick_bin = min(active_bins, key=lambda b: abs(b - pref_bin))
            return int(rng.choice(unqueried_per_bin[pick_bin]))

        n_pilot = (
            min(total_budget, max(2, min(6, total_budget // 2)))
            if total_budget >= 6
            else max(2, total_budget - 1)
        )
        if queries_used < n_pilot:
            sched = build_balanced_tail_pilot_bins(m_bins, n_pilot, grid.anchor_split)
            pref_bin = sched[queries_used] if queries_used < len(sched) else (m_bins - 1)
            pick_bin = min(active_bins, key=lambda b: abs(b - pref_bin))
            return int(rng.choice(unqueried_per_bin[pick_bin]))

        n_anom = int(np.sum(obs_labels == 1.0)) if len(obs_labels) > 0 else 0
        n_tail_obs = int(np.sum(obs_ranks >= 0.90)) if len(obs_ranks) > 0 else 0
        if n_anom == 0 and n_tail_obs < 2:
            pick_bin = active_bins[-1]
            return int(rng.choice(unqueried_per_bin[pick_bin]))

        spec = matern32_kl_spectrum(k_dim=self.cfg.k_dim, ell=self.cfg.ell)
        Phi_obs = evaluate_rank_basis(obs_ranks, k_dim=self.cfg.k_dim, basis_type=self.cfg.basis_type)
        Phi_eval = evaluate_rank_basis(grid.bin_ranks, k_dim=self.cfg.k_dim, basis_type=self.cfg.basis_type)
        w_cur = np.ones(len(obs_labels), dtype=np.float64)

        beta_cur, H_inv_cur, _, _ = _fit_single_scale_hkl(
            Phi_obs,
            obs_labels,
            w_cur,
            self.cfg.sigma0,
            self.cfg.tau_query,
            spec,
            mu1=self.cfg.mu1_query,
            max_iters=12,
            compute_lml=False,
        )
        eta_lin_cur = Phi_eval @ beta_cur
        eta_cur = _sigmoid(eta_lin_cur)
        d_eta = np.maximum(eta_cur * (1.0 - eta_cur), 1e-6)
        B_proj = d_eta[:, None] * Phi_eval
        sd_eta = np.sqrt(np.maximum(np.sum((B_proj @ H_inv_cur) * B_proj, axis=1), 1e-10))

        # Primary fast O(MK) Marginalized DUQ branch
        if self.cfg.query_mode == "mduq":
            c_r = max(float(cost_ratio), 1e-6)
            if objective == "operational_cost":
                eta_star = 1.0 / (1.0 + c_r)
            else:
                rho_hat = float(np.clip(np.sum(eta_cur * grid.bin_weights), 0.01, 0.99))
                eta_star = rho_hat / (rho_hat + c_r * (1.0 - rho_hat))

            acq = (
                grid.bin_weights
                * sd_eta
                * np.exp(-0.5 * ((eta_cur - eta_star) ** 2) / (sd_eta * sd_eta + float(self.cfg.duq_band_var)))
                + 1e-4 * sd_eta
            )
            pick_bin = max(active_bins, key=lambda b: float(acq[b]))
            return int(rng.choice(unqueried_per_bin[pick_bin]))

        # Rank-1 Sherman-Morrison-Woodbury Analytic-VoI branch (used by SMW ablation)
        gb_cur, go_cur, J_bal_cur = compute_analytic_risk_gains_and_jacobian(
            eta_cur, grid.bin_weights, grid.anchor_split, cost_ratio
        )
        J_B = J_bal_cur @ B_proj
        var_cur = np.maximum(np.sum((J_B @ H_inv_cur) * J_B, axis=1), 1e-10)
        sd_cur = np.sqrt(var_cur)
        u_cur, best_j_cur = _smw_eval_utility(
            eta_cur, sd_cur, grid, cost_ratio, objective, self.cfg, use_precomputed=(gb_cur, go_cur)
        )

        if len(active_bins) > self.cfg.max_voi_candidates:
            pos = np.linspace(0, len(active_bins) - 1, max(2, self.cfg.max_voi_candidates - 3), dtype=int)
            cand_set = {active_bins[i] for i in pos}
            cand_set.add(active_bins[-1])
            for near_b in (best_j_cur - 1, best_j_cur, grid.anchor_split - 1, grid.anchor_split):
                if near_b in active_bins:
                    cand_set.add(near_b)
            cand_bins = sorted(cand_set)
        else:
            cand_bins = active_bins

        progress = float(queries_used) / float(max(total_budget, 1))
        cov_coef = self.cfg.explore_weight * (1.0 - min(progress, 1.0))

        best_b = cand_bins[0]
        best_score = -1e18

        for b in cand_bins:
            phi_b = Phi_eval[b]
            v_b = H_inv_cur @ phi_b
            s_b = float(phi_b @ v_b)
            p_b = float(eta_cur[b])
            w_b = max(p_b * (1.0 - p_b), 1e-6)
            alpha_b = 1.0 / (1.0 + w_b * s_b)

            q_b = J_B @ v_b
            var_new = np.maximum(var_cur - (alpha_b * w_b) * (q_b * q_b), 1e-10)
            sd_new = np.sqrt(var_new)

            phi_v = Phi_eval @ v_b
            eta_1 = _sigmoid(eta_lin_cur + alpha_b * (1.0 - p_b) * phi_v)
            u1, _ = _smw_eval_utility(eta_1, sd_new, grid, cost_ratio, objective, self.cfg)

            eta_0 = _sigmoid(eta_lin_cur - alpha_b * p_b * phi_v)
            u0, _ = _smw_eval_utility(eta_0, sd_new, grid, cost_ratio, objective, self.cfg)

            evsi_b = p_b * u1 + (1.0 - p_b) * u0 - u_cur
            cov_b = float(sd_eta[b] * math.sqrt(max(float(grid.bin_weights[b]), 1e-4)))
            score_b = evsi_b + cov_coef * cov_b + 1e-5 * float(grid.bin_weights[b])
            if score_b > best_score:
                best_score = score_b
                best_b = b

        return int(rng.choice(unqueried_per_bin[best_b]))

    def adapt_pool(
        self,
        source_scores: np.ndarray,
        tau_source: float,
        unlabeled_scores: np.ndarray,
        oracle: BudgetedLabelOracle,
        cost_ratio: float = 1.0,
        objective: str = "balanced_risk",
        review_cost: float = 0.0,
        seed: int = 42,
        anchor_indices: list[int] | None = None,
    ) -> AdaptationResult:
        del review_cost
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)
        s_src = clean_scores(source_scores)
        s_u = clean_scores(unlabeled_scores)
        tau_s = float(tau_source)
        n_u = len(s_u)

        if n_u <= 2 or float(np.ptp(s_u)) <= 1e-12:
            return AdaptationResult(
                tau_adapted=tau_s,
                tau_source=tau_s,
                action="KEEP_NO_SHIFT",
                n_reviews=0,
                n_anomalies_found=0,
                n_normals_found=0,
                runtime_ms=(time.perf_counter() - t0) * 1000.0,
                diagnostics={"reason": "degenerate_pool"},
            )

        grid = build_rank_grid(s_u, tau_s, total_target_bins=self.cfg.total_target_bins)
        m_bins = len(grid.bin_indices)
        if m_bins <= 1:
            return AdaptationResult(
                tau_adapted=tau_s,
                tau_source=tau_s,
                action="KEEP_NO_SHIFT",
                n_reviews=0,
                n_anomalies_found=0,
                n_normals_found=0,
                runtime_ms=(time.perf_counter() - t0) * 1000.0,
                diagnostics={"reason": "single_bin"},
            )

        obs_indices: list[int] = []
        obs_ranks_l: list[float] = []
        obs_labels_l: list[float] = []

        if anchor_indices:
            for idx in anchor_indices:
                if oracle.remaining_budget <= 0:
                    break
                ii = int(idx)
                if 0 <= ii < n_u and not oracle.has_queried(ii):
                    lb = oracle.query(ii, sampling_prob=1.0)
                    obs_indices.append(ii)
                    obs_ranks_l.append(float(grid.item_ranks[ii]))
                    obs_labels_l.append(float(lb))

        total_budget = oracle.remaining_budget + len(obs_indices)
        if oracle.remaining_budget >= n_u:
            perm = rng.permutation(n_u)
            for idx in perm:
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
                pick_idx = self._select_next_query(
                    grid=grid,
                    unqueried_per_bin=unq_bins,
                    obs_ranks=np.asarray(obs_ranks_l, dtype=np.float64),
                    obs_labels=np.asarray(obs_labels_l, dtype=np.float64),
                    queries_used=len(obs_indices),
                    total_budget=max(total_budget, 1),
                    cost_ratio=cost_ratio,
                    objective=objective,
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

        n_anom = int(np.sum(obs_y == 1.0)) if len(obs_y) else 0
        n_norm = int(np.sum(obs_y == 0.0)) if len(obs_y) else 0

        if len(obs_y) == 0:
            return AdaptationResult(
                tau_adapted=tau_s,
                tau_source=tau_s,
                action="ABSTAIN_UNPROVEN",
                n_reviews=0,
                n_anomalies_found=0,
                n_normals_found=0,
                runtime_ms=(time.perf_counter() - t0) * 1000.0,
                diagnostics={"reason": "zero_budget"},
            )

        if n_anom == 0:
            if self.cfg.use_ccnqt:
                tau_nc, moved_nc, ncc_reason = contamination_certified_quantile_transport(
                    s_src, s_u, tau_s, obs_s, obs_y
                )
                tau_ad = tau_nc if moved_nc else tau_s
                reason_diag = ncc_reason
            else:
                tau_ad = tau_s
                reason_diag = "ccnqt_disabled"
            return AdaptationResult(
                tau_adapted=tau_ad,
                tau_source=tau_s,
                action=resolve_action(tau_ad, tau_s, proven_no_shift=False),
                n_reviews=oracle.queries_used,
                n_anomalies_found=0,
                n_normals_found=n_norm,
                runtime_ms=(time.perf_counter() - t0) * 1000.0,
                diagnostics={"path": "ccnqt", "reason": reason_diag},
            )

        theta_draws, theta_mean, post_diag = fit_hsdrad_posterior(
            obs_r, obs_y, grid.bin_ranks, self.cfg, rng=rng
        )
        gain_bal, gain_op = compute_exact_risk_gains(
            theta_draws,
            grid.bin_weights,
            grid.anchor_split,
            cost_ratio,
            rng=rng,
            n_pool=n_u,
            dirichlet_max_pool=self.cfg.dirichlet_max_pool,
            dirichlet_conc=self.cfg.dirichlet_conc,
        )
        _, tau_ad, util_ad, exp_op = select_downside_risk_threshold(
            gain_bal=gain_bal,
            gain_op=gain_op,
            theta_mean=theta_mean,
            grid=grid,
            tau_s=tau_s,
            cost_ratio=cost_ratio,
            objective=objective,
            lambda_down=self.cfg.lambda_down,
            gamma_op=self.cfg.gamma_op,
            op_margin=self.cfg.op_margin,
            min_util=self.cfg.min_util,
            low_rho_thresh=self.cfg.low_rho_thresh,
            low_rho_op_slack=self.cfg.low_rho_op_slack,
            gap_weight=self.cfg.gap_weight,
            low_rho_op_prob_min=0.0,
            rho_null=None,
        )

        return AdaptationResult(
            tau_adapted=tau_ad,
            tau_source=tau_s,
            action=resolve_action(tau_ad, tau_s, proven_no_shift=False),
            n_reviews=oracle.queries_used,
            n_anomalies_found=n_anom,
            n_normals_found=n_norm,
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
            diagnostics={
                "path": "hsdrad_bayes",
                "util": util_ad,
                "exp_op": exp_op,
                **post_diag,
            },
        )

    def run_stream(
        self,
        source_scores: np.ndarray,
        tau_source: float,
        stream_scores: np.ndarray,
        oracle: BudgetedLabelOracle,
        batch_size: int = 16,
        cost_ratio: float = 1.0,
        objective: str = "balanced_risk",
        review_cost: float = 0.0,
        seed: int = 42,
    ) -> StreamResult:
        stream_post_cfg = (
            replace(self.cfg, mu1_by_scale=(0.0,) * len(self.cfg.taus))
            if self.cfg.stream_zero_mean
            else self.cfg
        )

        def _draw_fn(
            obs_r: np.ndarray,
            obs_y: np.ndarray,
            eval_r: np.ndarray,
            obs_w: np.ndarray | None,
            rng: np.random.Generator,
        ) -> tuple[np.ndarray, float, float]:
            draws, _, diag = fit_hsdrad_posterior(
                obs_r, obs_y, eval_r, stream_post_cfg, rng=rng, obs_weights=obs_w, n_draws=96
            )
            return draws, float(diag["w_null"]), float(diag["rho_null"])

        return run_causal_stream_neon(
            source_scores=source_scores,
            tau_source=tau_source,
            stream_scores=stream_scores,
            oracle=oracle,
            posterior_draw_fn=_draw_fn,
            batch_size=batch_size,
            cost_ratio=cost_ratio,
            objective=objective,
            review_cost=review_cost,
            seed=seed,
            cfg=self.stream_cfg,
        )
