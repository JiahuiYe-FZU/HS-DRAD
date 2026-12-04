"""Scale-invariant, strictly UNLABELED rank-KS streaming drift & rollback monitor.

This monitor NEVER receives or inspects ground-truth labels b_y.
It maps incoming unlabeled batch scores through the source empirical CDF F_src(s) in [0, 1]
and tests distributional shift using the two-sample Kolmogorov-Smirnov statistic plus
unlabeled alarm-rate deviation. Because F_src is invariant under any strictly increasing
score transformation, the monitor behaves identically on bounded [0,1] visual scores and
unbounded non-visual scores.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


def compute_rank_u(source_scores: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Map scores to scale-invariant mid-rank CDF values u in (0, 1] wrt source_scores."""
    s_sorted = np.sort(np.asarray(source_scores, dtype=np.float64))
    n = float(max(len(s_sorted), 1))
    x_arr = np.asarray(x, dtype=np.float64)
    left = np.searchsorted(s_sorted, x_arr, side="left")
    right = np.searchsorted(s_sorted, x_arr, side="right")
    return (0.5 * (left + right) + 0.5) / (n + 1.0)


@dataclass
class MonitorStep:
    state: str  # HOLD | WAIT | QUERY
    ks_stat: float
    alarm_dev: float
    trigger_query: bool
    trigger_rollback: bool


class UnlabeledRankKSMonitor:
    """Purely unlabeled, strictly scale-invariant regime shift monitor."""

    def __init__(
        self,
        source_scores: np.ndarray,
        tau_source: float,
        window_size: int = 64,
        ks_trigger: float = 0.22,
        alarm_trigger: float = 0.10,
        persistence_steps: int = 3,
        ks_rollback: float = 0.12,
        alarm_rollback: float = 0.04,
    ) -> None:
        self._src_sorted = np.sort(np.asarray(source_scores, dtype=np.float64))
        self._tau_s = float(tau_source)
        self._alpha0 = float(np.mean(self._src_sorted > self._tau_s))
        self._win_u: deque[float] = deque(maxlen=int(window_size))
        self._win_alarm: deque[float] = deque(maxlen=int(window_size))
        self._ks_trigger = float(ks_trigger)
        self._alarm_trigger = float(alarm_trigger)
        self._persistence = int(persistence_steps)
        self._ks_rollback = float(ks_rollback)
        self._alarm_rollback = float(alarm_rollback)

        self._state: str = "HOLD"
        self._wait_count: int = 0
        self._calm_count: int = 0
        self._has_adapted: bool = False

    @property
    def state(self) -> str:
        return self._state

    def mark_adapted(self, adapted: bool) -> None:
        self._has_adapted = bool(adapted)

    def acknowledge_rollback(self) -> None:
        self._has_adapted = False
        self._state = "HOLD"
        self._wait_count = 0
        self._calm_count = 0

    def _window_stats(self) -> tuple[float, float]:
        if len(self._win_u) < 16:
            return 0.0, 0.0
        u = np.sort(np.asarray(self._win_u, dtype=np.float64))
        m = float(len(u))
        # Exact 1-sample KS distance of F_window(u) against Uniform(0, 1) (source rank distribution)
        ecdf_hi = np.arange(1, len(u) + 1, dtype=np.float64) / m
        ecdf_lo = np.arange(0, len(u), dtype=np.float64) / m
        d_ks = float(max(np.max(np.abs(ecdf_hi - u)), np.max(np.abs(u - ecdf_lo))))
        alarm_dev = float(abs(np.mean(self._win_alarm) - self._alpha0))
        return d_ks, alarm_dev

    def update(self, batch_scores: np.ndarray) -> MonitorStep:
        b = np.asarray(batch_scores, dtype=np.float64)
        u_batch = compute_rank_u(self._src_sorted, b)
        a_batch = (b > self._tau_s).astype(np.float64)
        for uv, av in zip(u_batch, a_batch):
            self._win_u.append(float(uv))
            self._win_alarm.append(float(av))

        d_ks, alarm_dev = self._window_stats()
        shifted = (d_ks >= self._ks_trigger) or (alarm_dev >= self._alarm_trigger)
        calm = (d_ks <= self._ks_rollback) and (alarm_dev <= self._alarm_rollback)

        trig_q = False
        trig_rb = False

        if self._state == "HOLD":
            if shifted:
                self._state = "WAIT"
                self._wait_count = 1
            else:
                self._wait_count = 0
        elif self._state == "WAIT":
            if shifted:
                self._wait_count += 1
                if self._wait_count >= self._persistence:
                    self._state = "QUERY"
                    trig_q = True
            else:
                self._state = "HOLD"
                self._wait_count = 0
        elif self._state == "QUERY":
            if self._has_adapted and calm:
                self._calm_count += 1
                if self._calm_count >= self._persistence:
                    trig_rb = True
            else:
                self._calm_count = 0

        return MonitorStep(
            state=self._state,
            ks_stat=d_ks,
            alarm_dev=alarm_dev,
            trigger_query=trig_q,
            trigger_rollback=trig_rb,
        )
