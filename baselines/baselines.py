"""Frozen reference and empirical Bayes binning baselines."""

from __future__ import annotations

import time
import numpy as np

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
from baselines.streaming_monitor import UnlabeledRankKSMonitor


def _eval_stream_summary(
    stream_scores: np.ndarray,
    stream_labels: np.ndarray,
    batch_taus: list[float],
    tau_source: float,
    batch_size: int,
    cost_ratio: float,
    oracle: BudgetedLabelOracle,
    n_keep_batches: int,
    n_adapt_up: int,
    n_adapt_down: int,
    n_abstain: int,
    n_trigger: int,
    n_rollback: int,
    final_action: str,
    runtime_ms: float,
) -> StreamResult:
    s_arr = np.asarray(stream_scores, dtype=np.float64)
    y_arr = np.asarray(stream_labels, dtype=int)
    n_b = len(batch_taus)
    n_tot = n_b * batch_size
    s_eval = s_arr[:n_tot]
    y_eval = y_arr[:n_tot]

    pred_a = np.empty(n_tot, dtype=int)
    pred_f = (s_eval > tau_source).astype(int)
    ba_a_list, ba_f_list = [], []
    for t, tau_t in enumerate(batch_taus):
        lo, hi = t * batch_size, (t + 1) * batch_size
        pa = (s_eval[lo:hi] > tau_t).astype(int)
        pf = pred_f[lo:hi]
        pred_a[lo:hi] = pa
        # Only accumulate batch-level BA if both classes or compute globally
        ba_a_b, _, _ = classify_rates(y_eval[lo:hi], pa)
        ba_f_b, _, _ = classify_rates(y_eval[lo:hi], pf)
        ba_a_list.append(ba_a_b)
        ba_f_list.append(ba_f_b)

    # Global whole-stream rates (avoids single-class batch distortion on real chronological streams!)
    ba_a, fnr_a, fpr_a = classify_rates(y_eval, pred_a)
    ba_f, fnr_f, fpr_f = classify_rates(y_eval, pred_f)
    rbal_a = balanced_asymmetric_risk(fpr_a, fnr_a, cost_ratio)
    rbal_f = balanced_asymmetric_risk(fpr_f, fnr_f, cost_ratio)
    lop_a = operational_cost_risk(y_eval, pred_a, cost_ratio)
    lop_f = operational_cost_risk(y_eval, pred_f, cost_ratio)

    n_anom = sum(1 for r in oracle.query_log if r.label == 1)
    n_norm = sum(1 for r in oracle.query_log if r.label == 0)
    return StreamResult(
        delta_ba_pp=(ba_a - ba_f) * 100.0,
        delta_fpr_pp=(fpr_a - fpr_f) * 100.0,
        delta_fnr_pp=(fnr_a - fnr_f) * 100.0,
        delta_rbal_pp=(rbal_f - rbal_a) * 100.0,  # positive = risk reduction
        delta_lop_pp=(lop_f - lop_a) * 100.0,
        ba_stream_pp=ba_a * 100.0,
        ba_frozen_pp=ba_f * 100.0,
        fpr_pp=fpr_a * 100.0,
        fnr_pp=fnr_a * 100.0,
        rbal_pp=rbal_a * 100.0,
        lop_pp=lop_a * 100.0,
        n_reviews=oracle.queries_used,
        n_anomalies_found=n_anom,
        n_normals_found=n_norm,
        n_batches=n_b,
        n_keep_batches=n_keep_batches,
        n_adapt_up_events=n_adapt_up,
        n_adapt_down_events=n_adapt_down,
        n_abstain_events=n_abstain,
        n_trigger_events=n_trigger,
        n_rollback_events=n_rollback,
        final_action=final_action,
        runtime_ms=runtime_ms,
    )


def _posterior_risk_diffs(
    theta_draws: np.ndarray,  # (S_mc, M)
    bin_weights: np.ndarray,  # (M,)
    anchor_split: int,
    cost_ratio: float,
    objective: str,
) -> np.ndarray:
    """Compute posterior distribution of paired risk change Delta_R(j; anchor) for every boundary j.

    Negative Delta_R = RISK REDUCTION (improvement over frozen tau_s).
    Shapes returned: (S_mc, M + 1), where j in 0..M represents thresholding after bin j-1
    (j == anchor_split corresponds to tau_s, where Delta_R == 0 identically).
    """
    s_mc, m = theta_draws.shape
    c_r = max(float(cost_ratio), 1e-6)
    w_fp = 1.0 / (1.0 + c_r)
    w_fn = c_r / (1.0 + c_r)

    # Per-bin normal mass (1-theta)*w and anomaly mass theta*w
    mass_pos = theta_draws * bin_weights[None, :]  # (S_mc, M)
    mass_neg = (1.0 - theta_draws) * bin_weights[None, :]  # (S_mc, M)

    tot_pos = np.maximum(np.sum(mass_pos, axis=1, keepdims=True), 1e-6)
    tot_neg = np.maximum(np.sum(mass_neg, axis=1, keepdims=True), 1e-6)

    # Risk when threshold splits at j (bins < j predicted normal, bins >= j predicted anomaly)
    # Prefix sum of mass_pos gives FN mass; suffix sum of mass_neg gives FP mass
    zero_col = np.zeros((s_mc, 1), dtype=np.float64)
    cum_pos = np.concatenate([zero_col, np.cumsum(mass_pos, axis=1)], axis=1)  # (S_mc, M+1)
    cum_neg = np.concatenate([zero_col, np.cumsum(mass_neg, axis=1)], axis=1)

    fn_mass = cum_pos  # bins 0..j-1 predicted normal -> false negatives
    fp_mass = tot_neg - cum_neg  # bins j..M-1 predicted anomaly -> false positives

    if objective == "operational_cost":
        risk_j = w_fp * fp_mass + w_fn * fn_mass
    else:
        fpr_j = fp_mass / tot_neg
        fnr_j = fn_mass / tot_pos
        risk_j = w_fp * fpr_j + w_fn * fnr_j

    return risk_j - risk_j[:, [anchor_split]]

class FrozenBaseline(BaseDecisionAdaptor):
    name = "frozen"

    def adapt_pool(self, source_scores, tau_source, unlabeled_scores, oracle, cost_ratio=1.0, objective="balanced_risk", review_cost=0.0, seed=42, anchor_indices=None) -> AdaptationResult:
        t0 = time.perf_counter()
        return AdaptationResult(
            tau_adapted=float(tau_source),
            tau_source=float(tau_source),
            action="KEEP_NO_SHIFT",
            n_reviews=0,
            n_anomalies_found=0,
            n_normals_found=0,
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
        )


class SimpleBayesianBinningBaseline(BaseDecisionAdaptor):
    """Simple Bayesian Binning with Conservative Safety Gate (Berger 1985 empirical Bayes binning).

    Uses 6 anchor-aligned rank bins, independent Beta(0.5, 1.5) conjugate posteriors,
    uniform stratified sampling across bins, and a conservative posterior safety gate P(Delta_R < 0) >= 0.75.
    Explicitly omits EVSI, PAVA projection, and CVaR tail penalty.
    """
    name = "simple_bayes_bin_psafe"

    def __init__(
        self,
        n_lo_bins: int = 3,
        n_hi_bins: int = 3,
        alpha_prior: float = 0.5,
        beta_prior: float = 1.5,
        n_mc: int = 256,
        p_safe_min: float = 0.75,
        min_expected_gain: float = 0.005,
    ) -> None:
        self.n_lo_bins = int(n_lo_bins)
        self.n_hi_bins = int(n_hi_bins)
        self.alpha_prior = float(alpha_prior)
        self.beta_prior = float(beta_prior)
        self.n_mc = int(n_mc)
        self.p_safe_min = float(p_safe_min)
        self.min_expected_gain = float(min_expected_gain)

    def _build_bins(self, s_u: np.ndarray, tau_s: float):
        lo_idx = np.where(s_u <= tau_s)[0]
        hi_idx = np.where(s_u > tau_s)[0]
        bin_indices: list[np.ndarray] = []
        boundaries: list[float] = []

        if len(lo_idx) > 0:
            lo_sorted = lo_idx[np.argsort(s_u[lo_idx], kind="mergesort")]
            k_l = min(self.n_lo_bins, len(lo_sorted))
            chunks_l = np.array_split(lo_sorted, k_l)
            for ch in chunks_l:
                bin_indices.append(ch)
                boundaries.append(float(np.max(s_u[ch])))
            boundaries[-1] = float(tau_s)

        anchor_split = len(bin_indices)

        if len(hi_idx) > 0:
            hi_sorted = hi_idx[np.argsort(s_u[hi_idx], kind="mergesort")]
            k_h = min(self.n_hi_bins, len(hi_sorted))
            chunks_h = np.array_split(hi_sorted, k_h)
            for ch in chunks_h:
                bin_indices.append(ch)
                boundaries.append(float(np.max(s_u[ch])))

        return boundaries, bin_indices, anchor_split

    def adapt_pool(
        self,
        source_scores,
        tau_source,
        unlabeled_scores,
        oracle: BudgetedLabelOracle,
        cost_ratio: float = 1.0,
        objective: str = "balanced_risk",
        review_cost: float = 0.0,
        seed: int = 42,
        anchor_indices=None,
    ) -> AdaptationResult:
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)
        s_u = np.asarray(unlabeled_scores, dtype=np.float64)
        tau_s = float(tau_source)

        boundaries, bin_indices, anchor_split = self._build_bins(s_u, tau_s)
        m_bins = len(bin_indices)
        if m_bins <= 1:
            return AdaptationResult(tau_s, tau_s, "KEEP_NO_SHIFT", 0, 0, 0, (time.perf_counter() - t0) * 1000.0)

        bin_weights = np.asarray([len(b) / float(len(s_u)) for b in bin_indices], dtype=np.float64)
        bin_sizes = np.asarray([len(b) for b in bin_indices], dtype=int)
        k_pos = np.zeros(m_bins, dtype=np.float64)
        n_obs = np.zeros(m_bins, dtype=np.float64)

        # Uniform stratified round-robin sampling across non-empty bins
        unq_bins = [[int(i) for i in arr if not oracle.has_queried(int(i))] for arr in bin_indices]
        order = list(range(m_bins))
        rng.shuffle(order)
        step_idx = 0
        while oracle.remaining_budget > 0 and any(unq_bins):
            b_target = order[step_idx % len(order)]
            step_idx += 1
            if not unq_bins[b_target]:
                continue
            pick_idx = int(rng.choice(unq_bins[b_target]))
            lb = oracle.query(pick_idx, sampling_prob=1.0 / float(len(unq_bins[b_target])))
            n_obs[b_target] += 1.0
            k_pos[b_target] += float(lb)
            unq_bins[b_target].remove(pick_idx)

        # Draw posterior rates with finite-population correction
        alphas = self.alpha_prior + k_pos
        betas = self.beta_prior + (n_obs - k_pos)
        theta_super = rng.beta(alphas[None, :], betas[None, :], size=(self.n_mc, m_bins))
        
        # Finite population draws
        theta_draws = np.empty_like(theta_super)
        for m in range(m_bins):
            n_unq = bin_sizes[m] - int(n_obs[m])
            if n_unq <= 0:
                theta_draws[:, m] = k_pos[m] / float(bin_sizes[m])
            else:
                k_unq = rng.binomial(n_unq, theta_super[:, m])
                theta_draws[:, m] = (k_pos[m] + k_unq) / float(bin_sizes[m])

        # Evaluate risk differences
        # uses local _posterior_risk_diffs
        diffs = _posterior_risk_diffs(theta_draws, bin_weights, anchor_split, cost_ratio, objective)
        mean_diff = np.mean(diffs, axis=0)
        p_safe = np.mean(diffs < -1e-6, axis=0)

        best_j = anchor_split
        best_util = 0.0
        best_psafe = 1.0
        for j in range(diffs.shape[1]):
            if j == anchor_split:
                continue
            util_j = float(-mean_diff[j])
            if p_safe[j] >= self.p_safe_min and util_j > max(self.min_expected_gain, best_util):
                best_util = util_j
                best_j = j
                best_psafe = float(p_safe[j])

        min_score = float(np.min(s_u))
        max_score = float(np.max(s_u))
        if best_j == anchor_split:
            tau_ad = tau_s
        elif best_j == 0:
            tau_ad = min_score - 1e-6
        elif best_j >= len(boundaries):
            tau_ad = max_score + 1e-6
        else:
            tau_ad = float(boundaries[best_j - 1])

        act = resolve_action(tau_ad, tau_s, proven_no_shift=False)
        return AdaptationResult(
            tau_adapted=tau_ad,
            tau_source=tau_s,
            action=act,
            n_reviews=oracle.queries_used,
            n_anomalies_found=int(np.sum(k_pos)),
            n_normals_found=int(np.sum(n_obs - k_pos)),
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
            diagnostics={"p_safe": best_psafe, "mean_gain": best_util},
        )

    def run_stream(
        self,
        source_scores,
        tau_source,
        stream_scores,
        oracle: BudgetedLabelOracle,
        batch_size: int = 16,
        cost_ratio: float = 1.0,
        objective: str = "balanced_risk",
        review_cost: float = 0.0,
        seed: int = 42,
    ) -> StreamResult:
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)
        s_src = np.asarray(source_scores, dtype=np.float64)
        s_arr = np.asarray(stream_scores, dtype=np.float64)
        tau_s = float(tau_source)
        n_b = len(s_arr) // batch_size

        from baselines.streaming_monitor import UnlabeledRankKSMonitor
        mon = UnlabeledRankKSMonitor(s_src, tau_s)
        tau_cur = tau_s
        batch_taus = []
        keep_b = up_ev = dn_ev = abst_ev = trig_ev = rb_ev = 0

        arrived: list[float] = []
        cycle_start = 0

        # Fixed bin boundaries on reference source pool
        boundaries, _, anchor_split = self._build_bins(s_src, tau_s)
        m_bins = len(boundaries)

        for t in range(n_b):
            lo, hi = t * batch_size, (t + 1) * batch_size
            oracle.advance_visibility(hi - 1)
            batch_taus.append(tau_cur)
            b_s = s_arr[lo:hi]
            arrived.extend(float(v) for v in b_s)

            step = mon.update(b_s)
            if step.trigger_query:
                trig_ev += 1
            if step.trigger_rollback:
                rb_ev += 1
                tau_cur = tau_s
                mon.acknowledge_rollback()
                cycle_start = len(arrived)
                continue

            if step.state == "QUERY" and oracle.remaining_budget > 0:
                pool_slice = np.asarray(arrived[cycle_start:], dtype=np.float64)
                if len(pool_slice) < 4:
                    keep_b += 1
                    continue
                # Determine bin membership of pool_slice based on fixed boundaries
                bin_assignment = np.digitize(pool_slice, boundaries)
                bin_assignment = np.clip(bin_assignment, 0, m_bins - 1)

                unq_indices = [cycle_start + i for i in range(len(pool_slice)) if not oracle.has_queried(cycle_start + i)]
                if unq_indices:
                    pick_gi = int(rng.choice(unq_indices))
                    oracle.query(pick_gi)

                # Collect observations in cycle
                k_pos = np.zeros(m_bins, dtype=np.float64)
                n_obs = np.zeros(m_bins, dtype=np.float64)
                bin_sizes = np.bincount(bin_assignment, minlength=m_bins)
                bin_weights = bin_sizes / float(len(pool_slice))

                for i in range(len(pool_slice)):
                    gi = cycle_start + i
                    if oracle.has_queried(gi):
                        b_id = bin_assignment[i]
                        n_obs[b_id] += 1.0
                        k_pos[b_id] += float(oracle._queried[gi])

                alphas = self.alpha_prior + k_pos
                betas = self.beta_prior + (n_obs - k_pos)
                theta_super = rng.beta(alphas[None, :], betas[None, :], size=(self.n_mc, m_bins))
                theta_draws = np.empty_like(theta_super)
                for m in range(m_bins):
                    n_unq = bin_sizes[m] - int(n_obs[m])
                    if n_unq <= 0:
                        theta_draws[:, m] = k_pos[m] / float(max(bin_sizes[m], 1))
                    else:
                        k_unq = rng.binomial(n_unq, theta_super[:, m])
                        theta_draws[:, m] = (k_pos[m] + k_unq) / float(bin_sizes[m])

                # uses local _posterior_risk_diffs
                diffs = _posterior_risk_diffs(theta_draws, bin_weights, anchor_split, cost_ratio, objective)
                mean_diff = np.mean(diffs, axis=0)
                p_safe = np.mean(diffs < -1e-6, axis=0)

                best_j = anchor_split
                best_util = 0.0
                for j in range(diffs.shape[1]):
                    if j == anchor_split:
                        continue
                    util_j = float(-mean_diff[j])
                    if p_safe[j] >= self.p_safe_min and util_j > max(self.min_expected_gain, best_util):
                        best_util = util_j
                        best_j = j

                min_score = float(np.min(pool_slice))
                max_score = float(np.max(pool_slice))
                if best_j == anchor_split:
                    tau_new = tau_s
                elif best_j == 0:
                    tau_new = min_score - 1e-6
                elif best_j >= len(boundaries):
                    tau_new = max_score + 1e-6
                else:
                    tau_new = float(boundaries[best_j - 1])

                prev_tau = tau_cur
                tau_cur = tau_new
                mon.mark_adapted(abs(tau_cur - tau_s) > 1e-12)
                if tau_cur > prev_tau + 1e-12:
                    up_ev += 1
                elif tau_cur < prev_tau - 1e-12:
                    dn_ev += 1
                elif abs(tau_cur - tau_s) <= 1e-12:
                    abst_ev += 1
                else:
                    keep_b += 1
            else:
                keep_b += 1

        act = resolve_action(tau_cur, tau_s, proven_no_shift=(trig_ev == 0))
        return _eval_stream_summary(
            s_arr, oracle._labels, batch_taus, tau_s, batch_size, cost_ratio,
            oracle, keep_b, up_ev, dn_ev, abst_ev, trig_ev, rb_ev, act, (time.perf_counter() - t0) * 1000.0,
        )

