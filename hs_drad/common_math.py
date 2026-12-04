"""Shared mathematical primitives for HS-DRAD threshold adaptation.

Includes:
- Scale-invariant rank-grid construction aligned at tau_source.
- Exact Rank-Space Integral Risk Decomposition (balanced & operational risk gains + exact Jacobian).
- Cliff-free downside-risk (expected shortfall / Omega-style) threshold selection (MC & closed-form Gaussian).
- Contamination-Certified Normal Quantile Transport (CCNQT) for zero-positive pools.
- Tail-aware deterministic pilot query scheduling.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import ndtr


_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


def clean_scores(scores: np.ndarray) -> np.ndarray:
    """Replace non-finite values safely without altering finite score ordering."""
    arr = np.asarray(scores, dtype=np.float64)
    if arr.size == 0:
        return arr
    finite_mask = np.isfinite(arr)
    if np.all(finite_mask):
        return arr
    if not np.any(finite_mask):
        return np.zeros_like(arr)
    med = float(np.median(arr[finite_mask]))
    lo = float(np.min(arr[finite_mask])) - 1.0
    hi = float(np.max(arr[finite_mask])) + 1.0
    out = arr.copy()
    out[np.isnan(arr)] = med
    out[np.isposinf(arr)] = hi
    out[np.isneginf(arr)] = lo
    return out


def compute_pool_midranks(scores: np.ndarray) -> np.ndarray:
    """Scale-invariant tie-aware mid-rank transformation into (0, 1)."""
    n = len(scores)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if n == 1:
        return np.array([0.5], dtype=np.float64)
    order = np.argsort(scores, kind="mergesort")
    sorted_s = scores[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_r / (n + 1.0)
        i = j + 1
    return ranks


@dataclass
class RankBinGrid:
    """Mass-proportional anchor-aligned micro-bin discretization on target unlabeled pool."""

    boundaries: list[float]
    bin_indices: list[np.ndarray]
    anchor_split: int
    bin_weights: np.ndarray
    bin_ranks: np.ndarray
    item_ranks: np.ndarray
    item_to_bin: np.ndarray
    min_score: float
    max_score: float
    bin_min_scores: np.ndarray
    bin_max_scores: np.ndarray


def build_rank_grid(
    s_pool: np.ndarray,
    tau_s: float,
    total_target_bins: int = 24,
    n_lo_max: int = 22,
    n_hi_max: int = 22,
    min_bin_size: int | None = None,
) -> RankBinGrid:
    """Partition s_pool into mass-balanced micro-bins strictly aligned at tau_s."""
    s_u = clean_scores(s_pool)
    n = len(s_u)
    ranks = compute_pool_midranks(s_u)
    if n == 0:
        return RankBinGrid(
            boundaries=[],
            bin_indices=[],
            anchor_split=0,
            bin_weights=np.empty(0, dtype=np.float64),
            bin_ranks=np.empty(0, dtype=np.float64),
            item_ranks=ranks,
            item_to_bin=np.empty(0, dtype=int),
            min_score=float(tau_s),
            max_score=float(tau_s),
            bin_min_scores=np.empty(0, dtype=np.float64),
            bin_max_scores=np.empty(0, dtype=np.float64),
        )

    eff_min_bs = (1 if n <= 24 else 2) if min_bin_size is None else max(1, int(min_bin_size))
    lo_idx = np.where(s_u <= tau_s)[0]
    hi_idx = np.where(s_u > tau_s)[0]

    max_bins_possible = max(2, n // eff_min_bs)
    n_tot_bins = min(total_target_bins, max_bins_possible, n_lo_max + n_hi_max)
    if len(lo_idx) > 0 and len(hi_idx) > 0:
        prop_lo = int(round(n_tot_bins * (len(lo_idx) / float(n))))
        max_l = max(1, len(lo_idx) // eff_min_bs) if len(lo_idx) >= eff_min_bs else 1
        max_h = max(1, len(hi_idx) // eff_min_bs) if len(hi_idx) >= eff_min_bs else 1
        k_l = max(1, min(n_lo_max, max_l, max(1, prop_lo)))
        k_h = max(1, min(n_hi_max, max_h, max(1, n_tot_bins - k_l)))
    elif len(lo_idx) > 0:
        max_l = max(1, len(lo_idx) // eff_min_bs) if len(lo_idx) >= eff_min_bs else 1
        k_l = max(1, min(n_lo_max, n_tot_bins, max_l))
        k_h = 0
    else:
        max_h = max(1, len(hi_idx) // eff_min_bs) if len(hi_idx) >= eff_min_bs else 1
        k_l = 0
        k_h = max(1, min(n_hi_max, n_tot_bins, max_h))

    bin_indices: list[np.ndarray] = []
    boundaries: list[float] = []

    if len(lo_idx) > 0 and k_l > 0:
        lo_sorted = lo_idx[np.argsort(s_u[lo_idx], kind="mergesort")]
        for ch in np.array_split(lo_sorted, k_l):
            bin_indices.append(ch)
            boundaries.append(float(np.max(s_u[ch])))
        boundaries[-1] = float(tau_s)

    anchor_split = len(bin_indices)

    if len(hi_idx) > 0 and k_h > 0:
        hi_sorted = hi_idx[np.argsort(s_u[hi_idx], kind="mergesort")]
        for ch in np.array_split(hi_sorted, k_h):
            bin_indices.append(ch)
            boundaries.append(float(np.max(s_u[ch])))

    bin_weights = np.asarray([len(b) / float(n) for b in bin_indices], dtype=np.float64)
    bin_ranks = np.asarray([float(np.mean(ranks[b])) for b in bin_indices], dtype=np.float64)
    bin_min_scores = np.asarray([float(np.min(s_u[b])) for b in bin_indices], dtype=np.float64)
    bin_max_scores = np.asarray([float(np.max(s_u[b])) for b in bin_indices], dtype=np.float64)
    item_to_bin = np.empty(n, dtype=int)
    for bid, arr in enumerate(bin_indices):
        item_to_bin[arr] = bid

    return RankBinGrid(
        boundaries=boundaries,
        bin_indices=bin_indices,
        anchor_split=anchor_split,
        bin_weights=bin_weights,
        bin_ranks=bin_ranks,
        item_ranks=ranks,
        item_to_bin=item_to_bin,
        min_score=float(np.min(s_u)),
        max_score=float(np.max(s_u)),
        bin_min_scores=bin_min_scores,
        bin_max_scores=bin_max_scores,
    )


def boundary_idx_to_tau(
    best_j: int,
    grid: RankBinGrid,
    tau_s: float,
    gap_weight: float = 0.50,
) -> float:
    """Map split index j in 0..M to concrete scalar threshold using midpoint interpolation."""
    if best_j == grid.anchor_split:
        return float(tau_s)
    if best_j == 0:
        return float(grid.min_score - 1e-6)
    if best_j >= len(grid.boundaries):
        return float(grid.max_score + 1e-6)
    if len(grid.bin_max_scores) == len(grid.bin_indices) and 0 < best_j < len(grid.bin_indices):
        w_gap = float(gap_weight)
        return float((1.0 - w_gap) * grid.bin_max_scores[best_j - 1] + w_gap * grid.bin_min_scores[best_j])
    return float(grid.boundaries[best_j - 1])


def compute_exact_risk_gains(
    theta_draws: np.ndarray,
    bin_weights: np.ndarray,
    anchor_split: int,
    cost_ratio: float,
    rng: np.random.Generator | None = None,
    n_pool: int | None = None,
    dirichlet_max_pool: int = 48,
    dirichlet_conc: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute posterior distributions of (gain_bal, gain_op) relative to anchor_split.

    Positive values correspond to risk reduction over tau_source.
    Optionally applies Rubin Bayesian Bootstrap on bin weights for tiny unlabeled pools.
    """
    s_mc, m_bins = theta_draws.shape
    c_r = max(float(cost_ratio), 1e-6)
    w_fp = 1.0 / (1.0 + c_r)
    w_fn = c_r / (1.0 + c_r)

    if rng is not None and n_pool is not None and n_pool <= dirichlet_max_pool and m_bins > 0:
        alpha_w = np.maximum(
            bin_weights * float(max(n_pool, 1)) + float(dirichlet_conc) / float(m_bins),
            1e-3,
        )
        w_mat = rng.dirichlet(alpha_w, size=s_mc)
    else:
        w_mat = bin_weights[None, :]

    mass_pos = theta_draws * w_mat
    mass_neg = (1.0 - theta_draws) * w_mat

    tot_pos = np.maximum(np.sum(mass_pos, axis=1, keepdims=True), 1e-6)
    tot_neg = np.maximum(np.sum(mass_neg, axis=1, keepdims=True), 1e-6)

    zero_col = np.zeros((s_mc, 1), dtype=np.float64)
    fn_mass = np.concatenate([zero_col, np.cumsum(mass_pos, axis=1)], axis=1)
    cum_neg = np.concatenate([zero_col, np.cumsum(mass_neg, axis=1)], axis=1)
    fp_mass = tot_neg - cum_neg

    r_bal = w_fp * (fp_mass / tot_neg) + w_fn * (fn_mass / tot_pos)
    l_op = w_fp * fp_mass + w_fn * fn_mass

    gain_bal = r_bal[:, [anchor_split]] - r_bal
    gain_op = l_op[:, [anchor_split]] - l_op
    return gain_bal, gain_op


def compute_plugin_risk_gains(
    theta_mean: np.ndarray,
    bin_weights: np.ndarray,
    anchor_split: int,
    cost_ratio: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast 1D plug-in risk gains (gain_bal, gain_op) without Jacobian allocation."""
    m = len(theta_mean)
    w = np.asarray(bin_weights, dtype=np.float64)
    w_sum = float(np.sum(w))
    if w_sum <= 0.0 or m == 0:
        return np.zeros(m + 1), np.zeros(m + 1)
    t = np.clip(np.asarray(theta_mean, dtype=np.float64), 1e-5, 1.0 - 1e-5)

    c_r = max(float(cost_ratio), 1e-6)
    w_fp = 1.0 / (1.0 + c_r)
    w_fn = c_r / (1.0 + c_r)

    mass_pos = w * t
    mass_neg = w * (1.0 - t)
    rho = float(np.clip(np.sum(mass_pos), 1e-6, w_sum - 1e-6))
    one_minus_rho = max(w_sum - rho, 1e-6)

    fn_mass = np.empty(m + 1, dtype=np.float64)
    fn_mass[0] = 0.0
    fn_mass[1:] = np.cumsum(mass_pos)

    cum_neg = np.empty(m + 1, dtype=np.float64)
    cum_neg[0] = 0.0
    cum_neg[1:] = np.cumsum(mass_neg)
    fp_mass = one_minus_rho - cum_neg

    r_bal = w_fp * (fp_mass / one_minus_rho) + w_fn * (fn_mass / rho)
    l_op = w_fp * fp_mass + w_fn * fn_mass
    return r_bal[anchor_split] - r_bal, l_op[anchor_split] - l_op


def compute_analytic_risk_gains_and_jacobian(
    theta_mean: np.ndarray,
    bin_weights: np.ndarray,
    anchor_split: int,
    cost_ratio: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute plug-in (gain_bal, gain_op) and exact Jacobian J_bal[j, b] = d(gain_bal[j]) / d(theta[b])."""
    m = len(theta_mean)
    w = np.asarray(bin_weights, dtype=np.float64)
    w_sum = float(np.sum(w))
    if w_sum <= 0.0 or m == 0:
        return np.zeros(m + 1), np.zeros(m + 1), np.zeros((m + 1, m))
    t = np.clip(np.asarray(theta_mean, dtype=np.float64), 1e-5, 1.0 - 1e-5)

    c_r = max(float(cost_ratio), 1e-6)
    w_fp = 1.0 / (1.0 + c_r)
    w_fn = c_r / (1.0 + c_r)

    mass_pos = w * t
    mass_neg = w * (1.0 - t)
    rho = float(np.clip(np.sum(mass_pos), 1e-6, w_sum - 1e-6))
    one_minus_rho = max(w_sum - rho, 1e-6)

    fn_mass = np.empty(m + 1, dtype=np.float64)
    fn_mass[0] = 0.0
    fn_mass[1:] = np.cumsum(mass_pos)

    cum_neg = np.empty(m + 1, dtype=np.float64)
    cum_neg[0] = 0.0
    cum_neg[1:] = np.cumsum(mass_neg)
    fp_mass = one_minus_rho - cum_neg

    r_bal = w_fp * (fp_mass / one_minus_rho) + w_fn * (fn_mass / rho)
    l_op = w_fp * fp_mass + w_fn * fn_mass

    gain_bal = r_bal[anchor_split] - r_bal
    gain_op = l_op[anchor_split] - l_op

    # Exact partial derivative matrix dR[j, b] = d(r_bal[j]) / d(t[b])
    j_idx = np.arange(m + 1)[:, None]
    b_idx = np.arange(m)[None, :]
    ind_ge = (b_idx >= j_idx).astype(np.float64)  # 1_{b >= j}
    ind_lt = 1.0 - ind_ge                          # 1_{b < j}

    term_fp = (-ind_ge * one_minus_rho + fp_mass[:, None]) / (one_minus_rho * one_minus_rho)
    term_fn = (ind_lt * rho - fn_mass[:, None]) / (rho * rho)
    dR = (w_fp * term_fp + w_fn * term_fn) * w[None, :]

    J_bal = dR[[anchor_split], :] - dR
    return gain_bal, gain_op, J_bal


def gaussian_downside_utility(
    mu: np.ndarray,
    sd: np.ndarray,
    lambda_down: float,
) -> np.ndarray:
    """Closed-form E[G - lambda_down * max(0, -G)] for G ~ N(mu, sd^2)."""
    mu_arr = np.asarray(mu, dtype=np.float64)
    sd_arr = np.asarray(sd, dtype=np.float64)
    out = np.empty_like(mu_arr)
    pos_sd = sd_arr > 1e-9
    if np.any(pos_sd):
        m_p = mu_arr[pos_sd]
        s_p = sd_arr[pos_sd]
        z = m_p / s_p
        pdf_z = _INV_SQRT_2PI * np.exp(-0.5 * np.minimum(z * z, 700.0))
        cdf_neg_z = ndtr(-z)
        exp_neg = np.maximum(0.0, s_p * pdf_z - m_p * cdf_neg_z)
        out[pos_sd] = m_p - float(lambda_down) * exp_neg
    if np.any(~pos_sd):
        m_z = mu_arr[~pos_sd]
        out[~pos_sd] = m_z - float(lambda_down) * np.maximum(0.0, -m_z)
    return out


def expected_local_regret_scores(
    eta_mean: np.ndarray,
    sd_eta: np.ndarray,
    bin_weights: np.ndarray,
    cost_ratio: float,
    objective: str = "balanced_risk",
    explore_floor: float = 0.015,
    progress: float = 0.0,
) -> np.ndarray:
    """Hyperparameter-free Expected Local Regret (ELR) per rank bin for threshold refinement."""
    eta_arr = np.asarray(eta_mean, dtype=np.float64)
    sd_arr = np.maximum(np.asarray(sd_eta, dtype=np.float64), 1e-6)
    w_arr = np.asarray(bin_weights, dtype=np.float64)
    c_r = max(float(cost_ratio), 1e-6)
    if objective == "operational_cost":
        eta_star = 1.0 / (1.0 + c_r)
    else:
        rho_hat = float(np.clip(np.sum(eta_arr * w_arr), 0.01, 0.99))
        eta_star = rho_hat / (rho_hat + c_r * (1.0 - rho_hat))
    d = np.abs(eta_arr - eta_star) / sd_arr
    tail_int = np.maximum(0.0, _INV_SQRT_2PI * np.exp(-0.5 * np.minimum(d * d, 700.0)) - d * ndtr(-d))
    elr = w_arr * sd_arr * tail_int
    floor_coef = float(explore_floor) * (1.0 - min(max(float(progress), 0.0), 1.0)) + 1e-4
    return elr + floor_coef * w_arr * sd_arr


def select_downside_risk_threshold(
    gain_bal: np.ndarray,
    gain_op: np.ndarray,
    theta_mean: np.ndarray,
    grid: RankBinGrid,
    tau_s: float,
    cost_ratio: float,
    objective: str = "balanced_risk",
    lambda_down: float = 0.85,
    gamma_op: float = 0.80,
    op_margin: float = 0.012,
    min_util: float = 0.003,
    op_floor: float | None = None,
    low_rho_thresh: float = 0.12,
    low_rho_op_slack: float = 0.004,
    gap_weight: float = 0.50,
    low_rho_op_prob_min: float = 0.0,
    low_rho_op_prob_tol: float = 0.002,
    rho_null: float | None = None,
) -> tuple[int, float, float, float]:
    """Cliff-free downside-risk decision rule from Monte Carlo (gain_bal, gain_op) draws.

    Returns (best_j, tau_adapted, best_utility, expected_gain_op).
    """
    if len(grid.bin_indices) == 0:
        return 0, float(tau_s), 0.0, 0.0

    c_r = max(float(cost_ratio), 1e-6)
    mean_op = np.mean(gain_op, axis=0)

    if objective == "operational_cost":
        util = np.mean(gain_op - float(lambda_down) * np.maximum(0.0, -gain_op), axis=0)
    else:
        rho_post = float(np.clip(np.sum(theta_mean * grid.bin_weights), 0.01, 0.99))
        rho_op = min(rho_post, float(np.clip(rho_null, 0.01, 0.99))) if rho_null is not None else rho_post
        eta_bal_star = rho_op / (rho_op + c_r * (1.0 - rho_op))
        p_op_star = 1.0 / (1.0 + c_r)
        chi2_div = (max(0.0, p_op_star - eta_bal_star) ** 2) / max(eta_bal_star * (1.0 - eta_bal_star), 0.015)
        gamma_eff = float(np.clip(float(gamma_op) * chi2_div, 0.0, 1.50))

        down_bal = np.mean(gain_bal - float(lambda_down) * np.maximum(0.0, -gain_bal), axis=0)
        util = down_bal - gamma_eff * np.maximum(0.0, -mean_op - float(op_margin))

        if float(gamma_op) > 0.0 and rho_op < float(low_rho_thresh):
            util = np.where(mean_op < -float(low_rho_op_slack), -1e18, util)
        if float(low_rho_op_prob_min) > 0.0 and rho_op < float(low_rho_thresh):
            p_op_ok = np.mean(gain_op >= -float(low_rho_op_prob_tol), axis=0)
            util = np.where(p_op_ok < float(low_rho_op_prob_min), -1e18, util)
        if op_floor is not None:
            util = np.where(mean_op < float(op_floor), -1e18, util)

    util = util.copy()
    util[grid.anchor_split] = 0.0

    best_j = int(np.argmax(util))
    best_u = float(util[best_j])
    if best_j == grid.anchor_split or best_u <= float(min_util):
        return grid.anchor_split, float(tau_s), 0.0, 0.0

    tau_cand = boundary_idx_to_tau(best_j, grid, tau_s, gap_weight=gap_weight)
    return best_j, tau_cand, best_u, float(mean_op[best_j])


def contamination_certified_quantile_transport(
    source_scores: np.ndarray,
    target_scores: np.ndarray,
    tau_s: float,
    obs_scores: np.ndarray,
    obs_labels: np.ndarray,
    allow_downshift: bool = True,
    z_min: float = 3.0,
    up_ratio: float = 1.90,
    dn_ratio: float = 0.30,
) -> tuple[float, bool, str]:
    """Contamination-Certified Normal Quantile Transport (CCNQT) for zero-positive pools."""
    if len(obs_labels) < 3 or int(np.sum(obs_labels == 1)) > 0:
        return float(tau_s), False, "not_eligible"

    s_src = clean_scores(source_scores)
    s_tgt = clean_scores(target_scores)
    if len(s_src) < 20 or len(s_tgt) < 20:
        return float(tau_s), False, "insufficient_pool"

    med_tgt = float(np.median(s_tgt))
    upper_normals = int(np.sum((obs_labels == 0) & ((obs_scores > tau_s) | (obs_scores >= med_tgt))))
    if upper_normals < 2:
        return float(tau_s), False, "upper_tail_unverified"

    p0 = float(np.clip(np.mean(s_src <= tau_s), 0.50, 0.995))
    alpha0 = max(1.0 - p0, 1e-4)
    ft = float(np.mean(s_tgt <= tau_s))
    alpha_t = 1.0 - ft

    se = float(np.sqrt(p0 * (1.0 - p0) * (1.0 / len(s_tgt) + 1.0 / len(s_src))))
    z_stat = abs(ft - p0) / max(se, 1e-6)
    if z_stat < z_min:
        return float(tau_s), False, f"z_below_gate:{z_stat:.2f}"

    if alpha_t >= up_ratio * alpha0:
        tau_new = float(np.quantile(s_tgt, p0))
        if tau_new > tau_s + 1e-12:
            return tau_new, True, f"ccnqt_up:{p0:.3f}"
    elif allow_downshift and alpha_t <= dn_ratio * alpha0:
        tau_new = float(np.quantile(s_tgt, p0))
        if tau_new < tau_s - 1e-12:
            return tau_new, True, f"ccnqt_dn:{p0:.3f}"

    return float(tau_s), False, "within_tolerance"


def build_tail_aware_pilot_bins(
    m_bins: int,
    n_pilot: int,
    anchor_split: int,
) -> list[int]:
    """Deterministic tail-aware pilot bin schedule ensuring upper-tail and anchor coverage."""
    if m_bins <= 1 or n_pilot <= 0:
        return []
    if n_pilot == 1:
        return [m_bins - 1]

    anchor_rank = float(anchor_split) / float(max(m_bins, 1))
    if n_pilot == 2:
        q_targets = [max(0.03, min(0.50, anchor_rank)) if anchor_rank < 0.15 else 0.35, 0.97]
    else:
        body = np.linspace(0.12, 0.84, n_pilot - 1).tolist()
        if anchor_rank < 0.15:
            body[0] = max(0.03, anchor_rank)
        q_targets = body + [0.97]

    raw_bins = [int(np.clip(round(q * (m_bins - 1)), 0, m_bins - 1)) for q in q_targets]

    # Deduplicate cleanly while preserving exact count when m_bins >= n_pilot
    used: set[int] = set()
    out: list[int] = []
    for b in raw_bins:
        if b not in used:
            used.add(b)
            out.append(b)
        else:
            # Find nearest unused bin
            cands = [x for x in range(m_bins) if x not in used]
            if cands:
                nxt = min(cands, key=lambda x: abs(x - b))
                used.add(nxt)
                out.append(nxt)
            else:
                out.append(b)
    return out[:n_pilot]


def build_balanced_tail_pilot_bins(
    m_bins: int,
    n_pilot: int,
    anchor_split: int,
) -> list[int]:
    """Equal-mass midpoint pilot schedule with guaranteed upper-tail and anchor coverage."""
    if m_bins <= 1 or n_pilot <= 0:
        return []
    if n_pilot == 1:
        return [m_bins - 1]

    anchor_rank = float(anchor_split) / float(max(m_bins, 1))
    q_targets = [(k + 0.5) / float(n_pilot) for k in range(n_pilot)]
    q_targets[-1] = max(q_targets[-1], 0.955)
    if anchor_rank < 0.15:
        q_targets[0] = max(0.03, anchor_rank)

    raw_bins = [int(np.clip(round(q * (m_bins - 1)), 0, m_bins - 1)) for q in q_targets]

    used: set[int] = set()
    out: list[int] = []
    for b in raw_bins:
        if b not in used:
            used.add(b)
            out.append(b)
        else:
            cands = [x for x in range(m_bins) if x not in used]
            if cands:
                nxt = min(cands, key=lambda x: abs(x - b))
                used.add(nxt)
                out.append(nxt)
            else:
                out.append(b)
    return out[:n_pilot]
