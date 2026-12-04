"""Shared Strictly Causal Streaming Engine for HS-DRAD.

Features:
1. Strictly causal predict-before-observe batch loop (zero label peeking).
2. Anytime-valid Beta-Binomial tail-exceedance e-process wakeup + multi-epoch dormant budget reserve.
3. Global long-window (maxlen=2048) rank-grid construction for operational-loss estimation.
4. Pareto operational-loss floor & adaptive excess-alarm guard for streaming stability.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.special import betaln

from hs_drad.common_math import (
    build_rank_grid,
    build_tail_aware_pilot_bins,
    clean_scores,
    compute_exact_risk_gains,
    compute_pool_midranks,
    select_downside_risk_threshold,
)
from baselines.baselines import _eval_stream_summary
from baselines.interface import BudgetedLabelOracle, StreamResult, resolve_action
from baselines.streaming_monitor import compute_rank_u


PosteriorDrawFn = Callable[
    [np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.random.Generator],
    np.ndarray | tuple[np.ndarray, float] | tuple[np.ndarray, float, float],
]


@dataclass
class StreamingNeonConfig:
    long_window_size: int = 2048
    query_horizon: int = 512
    monitor_window: int = 32
    ks_trigger: float = 0.28
    alarm_trigger: float = 0.12
    ks_rollback: float = 0.10
    alarm_rollback: float = 0.03
    persistence_steps: int = 2
    rollback_persistence: int = 3
    # Staged pilot reservation & e-process wakeup
    pilot_budget: int = 4
    wakeup_probe_cap: int = 3
    dormant_ref_quantile: float = 0.97
    dormant_ref_size: int = 256
    wakeup_log_e_thresh: float = 3.0
    wakeup_ks: float = 0.22
    wakeup_persistence: int = 2
    dormant_decay_wt: float = 0.75
    dormant_decay_floor: float = 0.55
    # Query & decision cadence
    initial_pilot_queries: int = 6
    query_cooldown_batches: int = 3
    min_obs_before_adapt: int = 5
    min_pos_before_adapt: int = 2
    refresh_interval: int = 8
    ema_smooth: float = 0.80
    # Streaming operational-risk Pareto safeguards
    lambda_down_stream: float = 1.05
    gamma_op_stream: float = 1.60
    op_margin_stream: float = 0.002
    min_util_stream: float = 0.006
    op_floor_stream: float = -0.001
    low_rho_thresh_stream: float = 0.20
    low_rho_op_slack_stream: float = 0.0
    gap_weight_stream: float = 0.70
    alarm_guard_rate: float = 0.60
    alarm_guard_min_window: int = 512
    alarm_guard_patience: int = 3
    w_null_gate_stream: float = 1.0
    low_rho_op_prob_min_stream: float = 0.0
    low_rho_op_prob_tol_stream: float = 0.002


def _two_sample_ks(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 16 or len(b) < 16:
        return 0.0
    sa = np.sort(a)
    sb = np.sort(b)
    pts = np.sort(np.unique(np.concatenate([sa, sb])))
    ca = np.searchsorted(sa, pts, side="right") / float(len(sa))
    cb = np.searchsorted(sb, pts, side="right") / float(len(sb))
    return float(np.max(np.abs(ca - cb)))


def _beta_binomial_tail_log_evalue(k_exceed: int, n_tail: int, p0: float = 0.03, a1: float = 1.0, b1: float = 9.0) -> float:
    """Exact anytime-valid mixture Bayes factor / log e-value for tail exceedance rate shift."""
    if n_tail <= 0:
        return 0.0
    k = float(k_exceed)
    n = float(n_tail)
    p0_c = min(max(float(p0), 1e-4), 0.99)
    log_marg_h1 = float(betaln(a1 + k, b1 + n - k) - betaln(a1, b1))
    log_lik_h0 = k * math.log(p0_c) + (n - k) * math.log(1.0 - p0_c)
    return log_marg_h1 - log_lik_h0


def run_causal_stream_neon(
    source_scores: np.ndarray,
    tau_source: float,
    stream_scores: np.ndarray,
    oracle: BudgetedLabelOracle,
    posterior_draw_fn: PosteriorDrawFn,
    batch_size: int = 16,
    cost_ratio: float = 1.0,
    objective: str = "balanced_risk",
    review_cost: float = 0.0,
    seed: int = 42,
    cfg: StreamingNeonConfig | None = None,
) -> StreamResult:
    """Strictly causal streaming engine for HS-DRAD."""
    del review_cost
    t0 = time.perf_counter()
    st_cfg = cfg or StreamingNeonConfig()
    rng = np.random.default_rng(seed)

    s_src = clean_scores(source_scores)
    s_src_sorted = np.sort(s_src)
    s_arr = clean_scores(stream_scores)
    tau_s = float(tau_source)
    alpha0 = float(np.mean(s_src > tau_s)) if len(s_src) > 0 else 0.05

    n_b = len(s_arr) // max(int(batch_size), 1)
    if n_b == 0:
        return _eval_stream_summary(
            s_arr, oracle._labels, [], tau_s, batch_size, cost_ratio, oracle,
            0, 0, 0, 0, 0, 0, "KEEP_NO_SHIFT", (time.perf_counter() - t0) * 1000.0
        )

    mon_u: deque[float] = deque(maxlen=st_cfg.monitor_window)
    mon_alarm: deque[float] = deque(maxlen=st_cfg.monitor_window)
    long_win: deque[float] = deque(maxlen=st_cfg.long_window_size)
    cur_tail: deque[float] = deque(maxlen=64)

    # (global_idx, score, label, weight)
    obs_records: list[tuple[int, float, int, float]] = []

    state = "HOLD"
    wait_cnt = 0
    calm_cnt = 0
    wake_cnt = 0
    alarm_guard_cnt = 0
    has_adapted = False
    tau_cur = tau_s
    last_query_batch = -999
    last_rho_hat = 0.05
    guard_tau_floor: float | None = None

    pilot_cap = min(oracle.max_budget, max(3, st_cfg.pilot_budget))
    epoch_queries = 0
    epoch_pos = 0
    epoch_cap = pilot_cap
    wake_epoch = 0
    dormant_ref_list: list[float] = []
    dormant_ref: np.ndarray | None = None
    dormant_q_ref: float = tau_s

    batch_taus: list[float] = []
    keep_b = up_ev = dn_ev = abst_ev = trig_ev = rb_ev = 0
    arrived_all: list[float] = []

    for t in range(n_b):
        lo, hi = t * batch_size, (t + 1) * batch_size
        # Strictly causal: commit prediction BEFORE seeing batch t
        batch_taus.append(tau_cur)
        oracle.advance_visibility(hi - 1)

        b_s = s_arr[lo:hi]
        for val in b_s:
            fv = float(val)
            arrived_all.append(fv)
            long_win.append(fv)
            cur_tail.append(fv)

        u_b = compute_rank_u(s_src_sorted, b_s)
        a_b = (b_s > tau_s).astype(np.float64)
        for uv, av in zip(u_b, a_b):
            mon_u.append(float(uv))
            mon_alarm.append(float(av))

        if len(mon_u) < 16:
            keep_b += 1
            continue

        u_sorted = np.sort(np.asarray(mon_u, dtype=np.float64))
        m_len = float(len(u_sorted))
        ecdf_hi = np.arange(1, len(u_sorted) + 1, dtype=np.float64) / m_len
        ecdf_lo = np.arange(0, len(u_sorted), dtype=np.float64) / m_len
        d_ks = float(max(np.max(np.abs(ecdf_hi - u_sorted)), np.max(np.abs(u_sorted - ecdf_lo))))
        alarm_dev = float(abs(np.mean(mon_alarm) - alpha0))

        shifted = (d_ks >= st_cfg.ks_trigger) or (alarm_dev >= st_cfg.alarm_trigger)
        calm = (d_ks <= st_cfg.ks_rollback) and (alarm_dev <= st_cfg.alarm_rollback)

        if state == "HOLD":
            if shifted:
                state = "WAIT"
                wait_cnt = 2 if d_ks >= 0.36 else 1
            else:
                wait_cnt = 0
            keep_b += 1
            continue

        if state == "WAIT":
            if shifted:
                wait_cnt += (2 if d_ks >= 0.36 else 1)
                if wait_cnt >= st_cfg.persistence_steps:
                    state = "PILOT_QUERY"
                    trig_ev += 1
                    epoch_queries = 0
                    epoch_pos = 0
                    epoch_cap = min(oracle.remaining_budget, max(3, st_cfg.pilot_budget))
                else:
                    keep_b += 1
                    continue
            else:
                state = "HOLD"
                wait_cnt = 0
                keep_b += 1
                continue

        if state == "DORMANT_RESERVE":
            if dormant_ref is not None and len(cur_tail) >= 48 and oracle.remaining_budget > 0:
                tail_arr = np.asarray(cur_tail, dtype=np.float64)
                ks_wake = _two_sample_ks(dormant_ref, tail_arr)
                k_exceed = int(np.sum(tail_arr > dormant_q_ref))
                p0_tail = 1.0 - float(st_cfg.dormant_ref_quantile)
                log_e = _beta_binomial_tail_log_evalue(k_exceed, len(tail_arr), p0=p0_tail)
                wake_hit = (log_e >= st_cfg.wakeup_log_e_thresh) and (ks_wake >= st_cfg.wakeup_ks)
                if wake_hit:
                    wake_cnt += 1
                else:
                    wake_cnt = 0

                if wake_cnt >= st_cfg.wakeup_persistence:
                    obs_records = [
                        (gi, sc, lb, max(wt * st_cfg.dormant_decay_wt, st_cfg.dormant_decay_floor))
                        for gi, sc, lb, wt in obs_records
                    ]
                    state = "PILOT_QUERY"
                    wake_epoch += 1
                    epoch_queries = 0
                    epoch_pos = 0
                    epoch_cap = min(oracle.remaining_budget, max(1, st_cfg.wakeup_probe_cap))
                    trig_ev += 1
                    wake_cnt = 0
                    last_query_batch = -999
                else:
                    keep_b += 1
                    continue
            else:
                keep_b += 1
                continue

        # State in {"PILOT_QUERY", "ACTIVE_ADAPT"}
        if has_adapted and calm:
            calm_cnt += 1
            if calm_cnt >= st_cfg.rollback_persistence:
                rb_ev += 1
                tau_cur = tau_s
                has_adapted = False
                guard_tau_floor = None
                alarm_guard_cnt = 0
                state = "HOLD"
                wait_cnt = 0
                calm_cnt = 0
                continue
        else:
            calm_cnt = 0

        # Adaptive prevalence-bounded online excess-alarm guard
        if (
            st_cfg.alarm_guard_rate < 0.999
            and has_adapted
            and tau_cur < tau_s - 1e-12
            and len(long_win) >= st_cfg.alarm_guard_min_window
        ):
            win_check = np.asarray(long_win, dtype=np.float64)
            roll_alarm = float(np.mean(win_check > tau_cur))
            alarm_cap = max(float(st_cfg.alarm_guard_rate), last_rho_hat + alpha0 + 0.25)
            if roll_alarm > alarm_cap:
                alarm_guard_cnt += 1
                if alarm_guard_cnt >= st_cfg.alarm_guard_patience:
                    tau_cur = float(0.5 * (tau_cur + tau_s))
                    guard_tau_floor = tau_cur if guard_tau_floor is None else max(guard_tau_floor, tau_cur)
                    alarm_guard_cnt = 0
            else:
                alarm_guard_cnt = 0
        else:
            alarm_guard_cnt = 0

        # Check multi-epoch pilot completion with 0 positives -> enter DORMANT_RESERVE
        if state == "PILOT_QUERY":
            if epoch_pos >= 1:
                state = "ACTIVE_ADAPT"
            elif epoch_queries >= epoch_cap and oracle.remaining_budget > 0:
                ref_slice = arrived_all[-min(len(arrived_all), st_cfg.dormant_ref_size) :]
                dormant_ref_list.extend(ref_slice)
                if len(dormant_ref_list) > 768:
                    dormant_ref_list = dormant_ref_list[-768:]
                dormant_ref = np.asarray(dormant_ref_list, dtype=np.float64)
                dormant_q_ref = float(np.quantile(dormant_ref, st_cfg.dormant_ref_quantile))
                state = "DORMANT_RESERVE"
                wake_cnt = 0
                keep_b += 1
                continue

        win_arr = np.asarray(long_win, dtype=np.float64)
        if len(win_arr) < 16:
            keep_b += 1
            continue

        in_pilot = (len(obs_records) < st_cfg.initial_pilot_queries) or (state == "PILOT_QUERY") or (len(obs_records) < 8)
        cooldown = 1 if in_pilot else max(st_cfg.query_cooldown_batches, (t // 40))
        did_query = False

        can_query_more = (epoch_queries < epoch_cap) if state == "PILOT_QUERY" else (oracle.remaining_budget > 0)
        if can_query_more and oracle.remaining_budget > 0 and (t - last_query_batch) >= cooldown:
            if state == "PILOT_QUERY" and wake_epoch > 0:
                hz = 80
            else:
                hz = st_cfg.query_horizon
            vis_start = max(0, len(arrived_all) - hz)
            vis_scores = np.asarray(arrived_all[vis_start:], dtype=np.float64)
            g_q = build_rank_grid(vis_scores, tau_s, total_target_bins=16)
            unq = [
                [vis_start + int(i) for i in arr if not oracle.has_queried(vis_start + int(i))]
                for arr in g_q.bin_indices
            ]
            avail_b = [b for b in range(len(unq)) if unq[b]]
            if avail_b:
                pos_sc = [sc for _, sc, lb, _ in obs_records if lb == 1]
                neg_sc = [sc for _, sc, lb, _ in obs_records if lb == 0]
                if state == "PILOT_QUERY" and wake_epoch > 0:
                    m_unq = max(len(unq) - 1, 0)
                    targets = [m_unq, max(0, int(round(0.80 * m_unq))), max(0, int(round(0.55 * m_unq)))]
                    pb = targets[epoch_queries % len(targets)]
                    pick_b = min(avail_b, key=lambda x: abs(x - pb))
                    gi = int(rng.choice(unq[pick_b]))
                    samp_p = 1.0 / float(max(len(unq[pick_b]) * len(avail_b), 1))
                elif (
                    state == "ACTIVE_ADAPT"
                    and len(pos_sc) >= 1
                    and len(neg_sc) >= 1
                    and (len(obs_records) % 3 != 0)
                ):
                    vis_sorted = np.sort(vis_scores)
                    denom = float(len(vis_sorted) + 1)
                    pos_ranks = np.searchsorted(vis_sorted, np.asarray(pos_sc, dtype=np.float64), side="right") / denom
                    neg_ranks = np.searchsorted(vis_sorted, np.asarray(neg_sc, dtype=np.float64), side="right") / denom
                    min_pos_r = float(np.min(pos_ranks))
                    neg_below = neg_ranks[neg_ranks < min_pos_r]
                    lo_r = float(np.max(neg_below)) if len(neg_below) > 0 else float(np.median(neg_ranks))
                    target_r = 0.5 * (lo_r + min_pos_r)
                    vis_ranks = compute_pool_midranks(vis_scores)
                    all_unq = [idx for b in avail_b for idx in unq[b]]
                    gi = min(all_unq, key=lambda idx: abs(float(vis_ranks[idx - vis_start]) - target_r))
                    samp_p = 1.0 / float(max(len(all_unq), 1))
                else:
                    if len(obs_records) < st_cfg.initial_pilot_queries or state == "PILOT_QUERY" or (len(obs_records) % 2 == 1):
                        sched = build_tail_aware_pilot_bins(len(unq), max(st_cfg.initial_pilot_queries, 6), g_q.anchor_split)
                        pb = sched[len(obs_records) % len(sched)]
                        pick_b = min(avail_b, key=lambda x: abs(x - pb))
                    else:
                        pick_b = min(
                            avail_b,
                            key=lambda x: abs(g_q.boundaries[min(x, len(g_q.boundaries) - 1)] - tau_cur),
                        )
                    gi = int(rng.choice(unq[pick_b]))
                    samp_p = 1.0 / float(max(len(unq[pick_b]) * len(avail_b), 1))

                lb = oracle.query(gi, sampling_prob=samp_p)
                obs_records.append((gi, float(arrived_all[gi]), lb, 1.0))
                last_query_batch = t
                did_query = True
                epoch_queries += 1
                if lb == 1:
                    epoch_pos += 1
                    if state == "PILOT_QUERY":
                        state = "ACTIVE_ADAPT"

        # Supervised decision update on global long window
        if (did_query or (t % st_cfg.refresh_interval == 0)) and len(obs_records) >= st_cfg.min_obs_before_adapt:
            grid = build_rank_grid(win_arr, tau_s, total_target_bins=24)
            if len(grid.bin_indices) > 1:
                osc = np.asarray([sc for _, sc, _, _ in obs_records], dtype=np.float64)
                olb = np.asarray([lb for _, _, lb, _ in obs_records], dtype=np.float64)
                owt = np.asarray([wt for _, _, _, wt in obs_records], dtype=np.float64)
                n_pos = int(np.sum(olb == 1.0))
                tau_cand = tau_s

                if n_pos >= st_cfg.min_pos_before_adapt:
                    ork = np.searchsorted(np.sort(win_arr), osc, side="right") / float(len(win_arr) + 1)
                    ork = np.clip(ork, 1e-3, 1.0 - 1e-3)
                    post_out = posterior_draw_fn(ork, olb, grid.bin_ranks, owt, rng)
                    if isinstance(post_out, tuple):
                        if len(post_out) >= 3:
                            th_draws, w_null_s, rho_null_s = post_out[0], float(post_out[1]), float(post_out[2])
                        else:
                            th_draws, w_null_s, rho_null_s = post_out[0], float(post_out[1]), None
                    else:
                        th_draws, w_null_s, rho_null_s = post_out, 0.0, None
                    th_mean = np.mean(th_draws, axis=0)
                    rho_post_s = float(np.clip(np.sum(th_mean * grid.bin_weights), 0.01, 0.99))
                    last_rho_hat = (
                        min(rho_post_s, float(np.clip(rho_null_s, 0.01, 0.99)))
                        if rho_null_s is not None
                        else rho_post_s
                    )

                    if float(w_null_s) > float(st_cfg.w_null_gate_stream):
                        tau_cand = tau_s
                    else:
                        gain_bal, gain_op = compute_exact_risk_gains(
                            th_draws, grid.bin_weights, grid.anchor_split, cost_ratio
                        )
                        _, tau_cand, _, _ = select_downside_risk_threshold(
                            gain_bal=gain_bal,
                            gain_op=gain_op,
                            theta_mean=th_mean,
                            grid=grid,
                            tau_s=tau_s,
                            cost_ratio=cost_ratio,
                            objective=objective,
                            lambda_down=st_cfg.lambda_down_stream,
                            gamma_op=st_cfg.gamma_op_stream,
                            op_margin=st_cfg.op_margin_stream,
                            min_util=st_cfg.min_util_stream,
                            op_floor=st_cfg.op_floor_stream,
                            low_rho_thresh=st_cfg.low_rho_thresh_stream,
                            low_rho_op_slack=st_cfg.low_rho_op_slack_stream,
                            gap_weight=st_cfg.gap_weight_stream,
                            low_rho_op_prob_min=st_cfg.low_rho_op_prob_min_stream,
                            low_rho_op_prob_tol=st_cfg.low_rho_op_prob_tol_stream,
                            rho_null=rho_null_s,
                        )

                prev_tau = tau_cur
                if abs(tau_cand - tau_s) <= 1e-12:
                    tau_cur = tau_s
                    has_adapted = False
                    abst_ev += 1
                else:
                    if abs(tau_cur - tau_s) <= 1e-12:
                        tau_cur = tau_cand
                    else:
                        tau_cur = float(st_cfg.ema_smooth * tau_cand + (1.0 - st_cfg.ema_smooth) * tau_cur)
                    if guard_tau_floor is not None:
                        tau_cur = max(tau_cur, guard_tau_floor)
                    has_adapted = abs(tau_cur - tau_s) > 1e-12
                    if tau_cur > prev_tau + 1e-12:
                        up_ev += 1
                    elif tau_cur < prev_tau - 1e-12:
                        dn_ev += 1
                    else:
                        keep_b += 1
                continue

        keep_b += 1

    act = resolve_action(tau_cur, tau_s, proven_no_shift=(trig_ev == 0))
    return _eval_stream_summary(
        stream_scores=s_arr,
        stream_labels=oracle._labels,
        batch_taus=batch_taus,
        tau_source=tau_s,
        batch_size=batch_size,
        cost_ratio=cost_ratio,
        oracle=oracle,
        n_keep_batches=keep_b,
        n_adapt_up=up_ev,
        n_adapt_down=dn_ev,
        n_abstain=abst_ev,
        n_trigger=trig_ev,
        n_rollback=rb_ev,
        final_action=act,
        runtime_ms=(time.perf_counter() - t0) * 1000.0,
    )
