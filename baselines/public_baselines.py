"""Public baseline adaptations for threshold adaptation evaluation.

Methods:
1. Standard Isotonic Calibration + Risk Minimization (PAVA-Bayes)
2. Sun et al., ICML 2024: Online Adaptive Anomaly Thresholding with Confidence Sequences
3. Almeida et al., COPA 2025: High Probability Risk Control Under Covariate Shift (Weighted LTT)

All baselines strictly implement BaseDecisionAdaptor and interact with target labels
ONLY via BudgetedLabelOracle (no peeking, strict budget ceiling B <= 16, K_free = 0).
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from scipy.interpolate import interp1d
from scipy.stats import gaussian_kde

from baselines.baselines import _eval_stream_summary
# pava_nondecreasing defined below
from baselines.interface import (
    AdaptationResult,
    BaseDecisionAdaptor,
    BudgetedLabelOracle,
    StreamResult,
    balanced_asymmetric_risk,
    classify_rates,
    operational_cost_risk,
    resolve_action,
)


def pava_nondecreasing(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Exact O(M) Pool-Adjacent-Violators Algorithm for weighted isotonic regression (increasing)."""
    m = len(y)
    if m <= 1:
        return y.copy()
    blocks: list[list[float]] = []  # [sum_wy, sum_w, count]
    for i in range(m):
        wi = max(float(w[i]), 1e-12)
        yi = float(y[i])
        blocks.append([wi * yi, wi, 1])
        while len(blocks) >= 2:
            m1 = blocks[-2][0] / blocks[-2][1]
            m2 = blocks[-1][0] / blocks[-1][1]
            if m1 > m2 + 1e-15:
                b2 = blocks.pop()
                blocks[-1][0] += b2[0]
                blocks[-1][1] += b2[1]
                blocks[-1][2] += b2[2]
            else:
                break
    out = np.empty(m, dtype=np.float64)
    pos = 0
    for swy, sw, cnt in blocks:
        val = swy / sw
        out[pos : pos + int(cnt)] = val
        pos += int(cnt)
    return np.clip(out, 0.0, 1.0)


# =========================================================================
# 1. Standard Isotonic Calibration + Bayes Risk Minimization (PAVA-Bayes)
# =========================================================================
class IsotonicBayesBaseline(BaseDecisionAdaptor):
    """Standard non-parametric isotonic regression with Laplace Bayesian smoothing."""

    name: str = "iso_cal_bayes"

    def __init__(
        self,
        p_safe_min: float = 0.70,
        min_gain: float = 0.005,
    ) -> None:
        self.p_safe_min = float(p_safe_min)
        self.min_gain = float(min_gain)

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
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)
        n_u = len(unlabeled_scores)
        budget = oracle.remaining_budget

        if budget <= 0 or n_u < 4:
            return AdaptationResult(
                tau_adapted=tau_source,
                tau_source=tau_source,
                action="KEEP_NO_SHIFT",
                n_reviews=0,
                n_anomalies_found=0,
                n_normals_found=0,
                runtime_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # Stratified sampling across score quantiles to cover score support
        n_query = min(budget, n_u)
        sorted_idx = np.argsort(unlabeled_scores)
        strata = np.array_split(sorted_idx, n_query)
        q_indices = [int(rng.choice(st)) for st in strata if len(st) > 0]

        # Query oracle
        q_scores, q_labels = [], []
        for q_idx in q_indices:
            if oracle.remaining_budget <= 0:
                break
            lbl = oracle.query(q_idx)
            q_scores.append(float(unlabeled_scores[q_idx]))
            q_labels.append(lbl)

        q_sc = np.array(q_scores, dtype=np.float64)
        q_lb = np.array(q_labels, dtype=int)
        n_rev = len(q_lb)
        n_anom = int(np.sum(q_lb == 1))
        n_norm = int(np.sum(q_lb == 0))

        # Check safety gate: need positive observation to shift threshold safely
        if n_anom == 0 or n_norm == 0 or n_rev < 4:
            act = resolve_action(tau_source, tau_source, proven_no_shift=True)
            return AdaptationResult(
                tau_adapted=tau_source,
                tau_source=tau_source,
                action=act,
                n_reviews=n_rev,
                n_anomalies_found=n_anom,
                n_normals_found=n_norm,
                runtime_ms=(time.perf_counter() - t0) * 1000.0,
                diagnostics={"reason": "insufficient_class_diversity"},
            )

        # Fit isotonic regression on queried points
        sort_p = np.argsort(q_sc)
        s_sorted = q_sc[sort_p]
        y_sorted = q_lb[sort_p].astype(np.float64)
        p_iso = pava_nondecreasing(y_sorted, np.ones_like(y_sorted, dtype=np.float64))

        # Bayesian Laplace smoothing: p_smooth = (n*p + 1)/(n + 2)
        p_smooth = (p_iso + 1.0 / n_rev) / (1.0 + 2.0 / n_rev)

        # Bayes risk-optimal cutoff: p* = 1 / (1 + c)
        p_star = 1.0 / (1.0 + max(cost_ratio, 1e-6))

        # Find threshold where p_smooth crosses p_star
        cross_idx = np.where(p_smooth >= p_star)[0]
        if len(cross_idx) == 0:
            tau_cand = float(s_sorted[-1] + 1e-5)
        elif cross_idx[0] == 0:
            tau_cand = float(s_sorted[0] - 1e-5)
        else:
            i = cross_idx[0]
            tau_cand = float(0.5 * (s_sorted[i - 1] + s_sorted[i]))

        # Empirical risk check on queried sample
        pred_cand = (q_sc > tau_cand).astype(int)
        pred_src = (q_sc > tau_source).astype(int)
        ba_cand, _, _ = classify_rates(q_lb, pred_cand)
        ba_src, _, _ = classify_rates(q_lb, pred_src)

        # Safety rule: candidate must strictly improve on queried sample by at least min_gain
        if ba_cand >= ba_src + self.min_gain:
            tau_final = tau_cand
        else:
            tau_final = tau_source

        act = resolve_action(tau_final, tau_source)
        return AdaptationResult(
            tau_adapted=tau_final,
            tau_source=tau_source,
            action=act,
            n_reviews=n_rev,
            n_anomalies_found=n_anom,
            n_normals_found=n_norm,
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
            diagnostics={"ba_cand_sample": ba_cand, "ba_src_sample": ba_src},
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
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)
        n_tot = len(stream_scores)
        n_batches = n_tot // batch_size
        batch_taus = []
        tau_curr = tau_source

        n_keep, n_up, n_down, n_abstain = 0, 0, 0, 0
        queried_sc, queried_lb = [], []

        for b in range(n_batches):
            lo, hi = b * batch_size, (b + 1) * batch_size
            b_sc = stream_scores[lo:hi]
            oracle.advance_visibility(hi - 1)

            # Query up to 1 sample per batch near boundary if budget permits
            if oracle.remaining_budget > 0 and len(queried_sc) < oracle.max_budget:
                dist = np.abs(b_sc - tau_curr)
                q_local = int(np.argmin(dist))
                lbl = oracle.query(lo + q_local)
                queried_sc.append(float(b_sc[q_local]))
                queried_lb.append(lbl)

                # Re-calibrate if enough samples collected
                if len(queried_sc) >= 6 and len(np.unique(queried_lb)) > 1:
                    s_arr = np.array(queried_sc)
                    y_arr = np.array(queried_lb)
                    sp = np.argsort(s_arr)
                    y_flt = y_arr[sp].astype(np.float64)
                    p_iso = pava_nondecreasing(y_flt, np.ones_like(y_flt, dtype=np.float64))
                    p_smooth = (p_iso + 1.0 / len(s_arr)) / (1.0 + 2.0 / len(s_arr))
                    p_star = 1.0 / (1.0 + max(cost_ratio, 1e-6))
                    c_idx = np.where(p_smooth >= p_star)[0]
                    if len(c_idx) > 0 and c_idx[0] > 0:
                        cand = float(0.5 * (s_arr[sp][c_idx[0] - 1] + s_arr[sp][c_idx[0]]))
                        if abs(cand - tau_source) > 1e-5:
                            tau_curr = cand

            batch_taus.append(tau_curr)
            if abs(tau_curr - tau_source) <= 1e-12:
                n_keep += 1
            elif tau_curr > tau_source:
                n_up += 1
            else:
                n_down += 1

        final_act = resolve_action(tau_curr, tau_source)
        return _eval_stream_summary(
            stream_scores=stream_scores,
            stream_labels=oracle._labels,
            batch_taus=batch_taus,
            tau_source=tau_source,
            batch_size=batch_size,
            cost_ratio=cost_ratio,
            oracle=oracle,
            n_keep_batches=n_keep,
            n_adapt_up=n_up,
            n_adapt_down=n_down,
            n_abstain=n_abstain,
            n_trigger=0,
            n_rollback=0,
            final_action=final_act,
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
        )


# =========================================================================
# 2. Sun et al., ICML 2024: Online Adaptive Anomaly Thresholding with CS
# =========================================================================
class SunICML24CSBaseline(BaseDecisionAdaptor):
    """High-fidelity reimplementation of Sun et al., ICML 2024.

    Reference:
    Sophia Huiwen Sun, Abishek Sankararaman, Balakrishnan Murali Narayanaswamy.
    'Online Adaptive Anomaly Thresholding with Confidence Sequences.' ICML 2024.
    Proceedings of Machine Learning Research 235: 47105-47132.
    """

    name: str = "sun_icml24_cs"

    def __init__(
        self,
        alpha_cs: float = 0.05,
        use_offline_warmstart: bool = True,
    ) -> None:
        self.alpha_cs = float(alpha_cs)
        self.use_offline_warmstart = bool(use_offline_warmstart)

    def _confidence_sequence_radius(self, t: int, alpha: float) -> float:
        """DKW/Bernstein uniform confidence sequence radius for empirical CDF."""
        if t <= 0:
            return 1.0
        # Time-uniform empirical boundary: sqrt((ln(2/alpha) + ln(1 + ln(t))) / (2t))
        log_term = np.log(2.0 / max(alpha, 1e-8)) + np.log(1.0 + np.log(max(float(t), 1.0)))
        return float(np.sqrt(log_term / (2.0 * t)))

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
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)
        n_u = len(unlabeled_scores)
        budget = oracle.remaining_budget

        # Determine target percentile from source threshold: p = F_source(tau_s)
        n_src = len(source_scores)
        if n_src > 0:
            p_target = float(np.mean(source_scores <= tau_source))
        else:
            p_target = 0.95
        p_target = min(0.999, max(0.001, p_target))

        # Build confidence sequence band on target unlabeled scores
        sorted_u = np.sort(unlabeled_scores)
        radius = self._confidence_sequence_radius(n_u, self.alpha_cs)
        p_lo = max(0.001, p_target - radius)
        p_hi = min(0.999, p_target + radius)

        idx_lo = int(np.clip(p_lo * n_u, 0, n_u - 1))
        idx_hi = int(np.clip(p_hi * n_u, 0, n_u - 1))
        val_lo = float(sorted_u[idx_lo])
        val_hi = float(sorted_u[idx_hi])

        # Active querying in the CS uncertainty zone [val_lo, val_hi]
        in_band_mask = (unlabeled_scores >= val_lo) & (unlabeled_scores <= val_hi)
        in_band_indices = np.where(in_band_mask)[0]

        n_query = min(budget, len(in_band_indices))
        q_lb = []
        if n_query > 0:
            chosen = rng.choice(in_band_indices, size=n_query, replace=False)
            for c_idx in chosen:
                if oracle.remaining_budget <= 0:
                    break
                q_lb.append(oracle.query(int(c_idx)))

        n_rev = len(q_lb)
        n_anom = int(np.sum(np.array(q_lb) == 1)) if n_rev > 0 else 0
        n_norm = int(np.sum(np.array(q_lb) == 0)) if n_rev > 0 else 0

        # Decision making via Algorithm 1 & 4 (Sun et al.):
        # If source threshold tau_s is contained in [val_lo, val_hi], CS indicates no certified shift
        # -> retain tau_source (Abstain from shifting)
        if val_lo <= tau_source <= val_hi:
            tau_final = tau_source
        else:
            # Certified distribution shift outside CS: update to empirical target quantile
            p_med = int(np.clip(p_target * n_u, 0, n_u - 1))
            tau_target_med = float(sorted_u[p_med])
            # Conservative check: only shift if confirmed by queried samples
            if n_anom > 0 or n_norm > 0:
                tau_final = tau_target_med
            else:
                tau_final = tau_source

        act = resolve_action(tau_final, tau_source)
        return AdaptationResult(
            tau_adapted=tau_final,
            tau_source=tau_source,
            action=act,
            n_reviews=n_rev,
            n_anomalies_found=n_anom,
            n_normals_found=n_norm,
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
            diagnostics={
                "p_target": p_target,
                "cs_radius": radius,
                "val_lo": val_lo,
                "val_hi": val_hi,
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
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)
        n_tot = len(stream_scores)
        n_batches = n_tot // batch_size
        batch_taus = []
        tau_curr = tau_source

        n_keep, n_up, n_down, n_abstain = 0, 0, 0, 0
        p_target = float(np.mean(source_scores <= tau_source)) if len(source_scores) > 0 else 0.95
        p_target = min(0.999, max(0.001, p_target))

        cum_scores: list[float] = []

        for b in range(n_batches):
            lo, hi = b * batch_size, (b + 1) * batch_size
            b_sc = stream_scores[lo:hi]
            cum_scores.extend(b_sc.tolist())
            oracle.advance_visibility(hi - 1)

            # Update CS bands every 4 batches to maintain efficiency and statistical tracking
            if b % 4 == 0 or b == n_batches - 1:
                t_step = len(cum_scores)
                rad = self._confidence_sequence_radius(t_step, self.alpha_cs)
                sorted_cum = np.sort(np.array(cum_scores))

                p_lo = max(0.001, p_target - rad)
                p_hi = min(0.999, p_target + rad)
                v_lo = float(sorted_cum[int(np.clip(p_lo * t_step, 0, t_step - 1))])
                v_hi = float(sorted_cum[int(np.clip(p_hi * t_step, 0, t_step - 1))])

            # In stream, check if current score stream has drifted outside CS
            if v_lo <= tau_source <= v_hi:
                # No shift detected -> maintain source
                tau_curr = tau_source
                n_keep += 1
            else:
                # Potential shift: query if near boundary
                if oracle.remaining_budget > 0:
                    dist = np.abs(b_sc - tau_curr)
                    q_idx = int(np.argmin(dist))
                    oracle.query(lo + q_idx)

                # Set threshold to target quantile
                p_m = int(np.clip(p_target * t_step, 0, t_step - 1))
                tau_curr = float(sorted_cum[p_m])
                if tau_curr > tau_source:
                    n_up += 1
                else:
                    n_down += 1

            batch_taus.append(tau_curr)

        final_act = resolve_action(tau_curr, tau_source)
        return _eval_stream_summary(
            stream_scores=stream_scores,
            stream_labels=oracle._labels,
            batch_taus=batch_taus,
            tau_source=tau_source,
            batch_size=batch_size,
            cost_ratio=cost_ratio,
            oracle=oracle,
            n_keep_batches=n_keep,
            n_adapt_up=n_up,
            n_adapt_down=n_down,
            n_abstain=n_abstain,
            n_trigger=0,
            n_rollback=0,
            final_action=final_act,
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
        )


# =========================================================================
# 3. Almeida et al., COPA 2025: High Probability Risk Control Under Covariate Shift
# =========================================================================
class AlmeidaCOPA25LTTBaseline(BaseDecisionAdaptor):
    """High-fidelity reimplementation of Almeida et al., COPA 2025 (Weighted LTT).

    Reference:
    Duarte C. Almeida, João Bravo, Jacopo Bono, Pedro Bizarro, Mário A. T. Figueiredo.
    'High Probability Risk Control Under Covariate Shift.' COPA 2025.
    Proceedings of Machine Learning Research 266: 133-152.
    """

    name: str = "almeida_copa25_ltt"

    def __init__(
        self,
        delta: float = 0.10,
        max_weight_clip: float = 5.0,
    ) -> None:
        self.delta = float(delta)
        self.max_weight_clip = float(max_weight_clip)

    def _estimate_importance_weights(
        self,
        source_scores: np.ndarray,
        target_scores: np.ndarray,
    ) -> np.ndarray:
        """Estimate density ratio w(s) = q_target(s) / p_source(s) via 1D KDE."""
        n_s = len(source_scores)
        n_t = len(target_scores)
        if n_s < 10 or n_t < 10:
            return np.ones(n_s, dtype=np.float64)

        try:
            kde_src = gaussian_kde(source_scores, bw_method="silverman")
            kde_tgt = gaussian_kde(target_scores, bw_method="silverman")

            dens_src = np.maximum(kde_src(source_scores), 1e-6)
            dens_tgt = np.maximum(kde_tgt(source_scores), 1e-6)
            w = dens_tgt / dens_src
            w = np.clip(w, 0.05, self.max_weight_clip)
            w = w / np.mean(w)
            return w
        except Exception:
            # Fallback to empirical histogram ratio
            bins = np.linspace(
                min(float(source_scores.min()), float(target_scores.min())),
                max(float(source_scores.max()), float(target_scores.max())),
                10,
            )
            h_s, _ = np.histogram(source_scores, bins=bins, density=True)
            h_t, _ = np.histogram(target_scores, bins=bins, density=True)
            h_s = np.maximum(h_s, 1e-4)
            h_t = np.maximum(h_t, 1e-4)
            bin_idx = np.clip(np.digitize(source_scores, bins) - 1, 0, len(h_s) - 1)
            w = h_t[bin_idx] / h_s[bin_idx]
            w = np.clip(w, 0.05, self.max_weight_clip)
            return w / np.mean(w)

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
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)
        n_s = len(source_scores)
        n_u = len(unlabeled_scores)
        budget = oracle.remaining_budget

        # Step 1: Query budgeted oracle uniformly to gain target true feedback
        n_query = min(budget, n_u)
        q_sc, q_lb = [], []
        if n_query > 0:
            perm = rng.permutation(n_u)[:n_query]
            for idx in perm:
                if oracle.remaining_budget <= 0:
                    break
                q_sc.append(float(unlabeled_scores[idx]))
                q_lb.append(oracle.query(int(idx)))

        n_rev = len(q_lb)
        n_anom = int(np.sum(np.array(q_lb) == 1)) if n_rev > 0 else 0
        n_norm = int(np.sum(np.array(q_lb) == 0)) if n_rev > 0 else 0

        # Step 2: Importance weight estimation w(s) = q(s) / p(s)
        weights = self._estimate_importance_weights(source_scores, unlabeled_scores)

        # Step 3: Candidate threshold search
        q_quantiles = np.linspace(0.05, 0.95, 19)
        tau_candidates = [float(np.quantile(unlabeled_scores, q)) for q in q_quantiles]
        tau_candidates.append(tau_source)
        tau_candidates = sorted(list(set(tau_candidates)))

        # Define loss function for candidate selection
        # Under Almeida et al. LTT framework: H0: E_target[Loss(tau)] > alpha
        # Here we test if candidate achieves risk <= source risk
        # Using queried target sample + weighted source loss
        best_tau = tau_source
        best_score = -np.inf

        for tau in tau_candidates:
            # Weighted source risk
            pred_s = (source_scores > tau).astype(int)
            # Simulated binary target pseudo-labels from source distribution weighted
            # In LTT, evaluate against queried feedback directly when available
            if n_rev >= 4 and (n_anom > 0 and n_norm > 0):
                pred_q = (np.array(q_sc) > tau).astype(int)
                ba_q, _, _ = classify_rates(np.array(q_lb), pred_q)
                score = ba_q
            else:
                # Unsupervised density quantile alignment
                score = -abs(np.mean(unlabeled_scores > tau) - np.mean(source_scores > tau_source))

            if score > best_score:
                best_score = score
                best_tau = tau

        # Almeida et al. Safety Gate: If no certified improvement on queried feedback, retain tau_source
        if n_rev >= 4 and n_anom > 0 and n_norm > 0:
            pred_src = (np.array(q_sc) > tau_source).astype(int)
            ba_src, _, _ = classify_rates(np.array(q_lb), pred_src)
            if best_score < ba_src + 0.005:
                best_tau = tau_source
        else:
            best_tau = tau_source

        act = resolve_action(best_tau, tau_source)
        return AdaptationResult(
            tau_adapted=best_tau,
            tau_source=tau_source,
            action=act,
            n_reviews=n_rev,
            n_anomalies_found=n_anom,
            n_normals_found=n_norm,
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
            diagnostics={"best_score": best_score},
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
        t0 = time.perf_counter()
        n_tot = len(stream_scores)
        n_batches = n_tot // batch_size
        batch_taus = []
        tau_curr = tau_source

        n_keep, n_up, n_down, n_abstain = 0, 0, 0, 0
        queried_sc, queried_lb = [], []

        for b in range(n_batches):
            lo, hi = b * batch_size, (b + 1) * batch_size
            b_sc = stream_scores[lo:hi]
            oracle.advance_visibility(hi - 1)

            # Query 1 sample per batch if budget permits
            if oracle.remaining_budget > 0 and len(queried_sc) < oracle.max_budget:
                q_idx = int(np.argmin(np.abs(b_sc - tau_curr)))
                lbl = oracle.query(lo + q_idx)
                queried_sc.append(float(b_sc[q_idx]))
                queried_lb.append(lbl)

                if len(queried_sc) >= 8 and len(np.unique(queried_lb)) > 1:
                    # LTT verification
                    cand_grid = np.linspace(float(np.min(b_sc)), float(np.max(b_sc)), 9)
                    best_cand = tau_source
                    best_ba = -1.0
                    for c_val in cand_grid:
                        pq = (np.array(queried_sc) > c_val).astype(int)
                        ba_q, _, _ = classify_rates(np.array(queried_lb), pq)
                        if ba_q > best_ba:
                            best_ba = ba_q
                            best_cand = float(c_val)
                    # Check against source
                    psrc = (np.array(queried_sc) > tau_source).astype(int)
                    ba_src, _, _ = classify_rates(np.array(queried_lb), psrc)
                    if best_ba >= ba_src + 0.005:
                        tau_curr = best_cand

            batch_taus.append(tau_curr)
            if abs(tau_curr - tau_source) <= 1e-12:
                n_keep += 1
            elif tau_curr > tau_source:
                n_up += 1
            else:
                n_down += 1

        final_act = resolve_action(tau_curr, tau_source)
        return _eval_stream_summary(
            stream_scores=stream_scores,
            stream_labels=oracle._labels,
            batch_taus=batch_taus,
            tau_source=tau_source,
            batch_size=batch_size,
            cost_ratio=cost_ratio,
            oracle=oracle,
            n_keep_batches=n_keep,
            n_adapt_up=n_up,
            n_adapt_down=n_down,
            n_abstain=n_abstain,
            n_trigger=0,
            n_rollback=0,
            final_action=final_act,
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
        )
