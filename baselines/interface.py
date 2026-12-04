"""Unified algorithm interface, strictly budgeted label oracle, and cost metrics.

Design guarantees enforced at the interface level:
1. No domain, dataset, detector, or is_bounded_visual parameter exists anywhere in the API.
2. Target labels y_pool are strictly private inside BudgetedLabelOracle and only exposed
   via query(idx), which enforces:
   - causal visibility bound: idx <= max_visible_idx
   - strict budget ceiling: queries_used < max_budget
   - zero free target labels: K_free = 0 by default
3. Every method outputs standardized AdaptationResult / StreamResult with complete
   action counts (keep / abstain / adapt_up / adapt_down), costs, and execution trace.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class QueryRecord:
    step: int
    item_idx: int
    score: float
    label: int
    sampling_prob: float


class BudgetedLabelOracle:
    """Private label oracle enforcing causal horizon, budget limit, and query audit."""

    def __init__(
        self,
        scores: np.ndarray,
        labels: np.ndarray,
        max_budget: int,
        max_visible_idx: int | None = None,
    ) -> None:
        self._scores = np.asarray(scores, dtype=np.float64)
        self._labels = np.asarray(labels, dtype=int)
        if len(self._scores) != len(self._labels):
            raise ValueError("scores and labels must have equal length")
        self._max_budget = max(0, int(max_budget))
        self._max_visible_idx = len(self._scores) - 1 if max_visible_idx is None else int(max_visible_idx)
        self._queried: dict[int, int] = {}
        self._log: list[QueryRecord] = []

    @property
    def max_budget(self) -> int:
        return self._max_budget

    @property
    def queries_used(self) -> int:
        return len(self._log)

    @property
    def remaining_budget(self) -> int:
        return max(0, self._max_budget - len(self._log))

    @property
    def max_visible_idx(self) -> int:
        return self._max_visible_idx

    @property
    def query_log(self) -> list[QueryRecord]:
        return list(self._log)

    def advance_visibility(self, new_max_visible_idx: int) -> None:
        if new_max_visible_idx < self._max_visible_idx:
            raise ValueError("Causal visibility horizon cannot move backward")
        self._max_visible_idx = min(int(new_max_visible_idx), len(self._scores) - 1)

    def has_queried(self, idx: int) -> bool:
        return int(idx) in self._queried

    def query(self, idx: int, sampling_prob: float = 1.0) -> int:
        i = int(idx)
        if i < 0 or i > self._max_visible_idx:
            raise IndexError(f"Causal/bounds violation: idx={i}, max_visible_idx={self._max_visible_idx}")
        if i in self._queried:
            return self._queried[i]
        if len(self._log) >= self._max_budget:
            raise RuntimeError(f"Budget exceeded: {len(self._log)} >= {self._max_budget}")
        lbl = int(self._labels[i])
        sc = float(self._scores[i])
        self._queried[i] = lbl
        self._log.append(
            QueryRecord(
                step=len(self._log) + 1,
                item_idx=i,
                score=sc,
                label=lbl,
                sampling_prob=max(float(sampling_prob), 1e-12),
            )
        )
        return lbl


def classify_rates(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    n_neg = int(np.sum(y_true == 0))
    n_pos = int(np.sum(y_true == 1))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    fpr = fp / n_neg if n_neg > 0 else 0.0
    fnr = fn / n_pos if n_pos > 0 else 0.0
    ba = 1.0 - 0.5 * (fpr + fnr)
    return float(ba), float(fnr), float(fpr)


def balanced_asymmetric_risk(fpr: float, fnr: float, cost_ratio: float = 1.0) -> float:
    """Class-balanced asymmetric risk: (1*FPR + c*FNR)/(1+c) in [0, 1]."""
    c = max(float(cost_ratio), 1e-6)
    return float((fpr + c * fnr) / (1.0 + c))


def operational_cost_risk(y_true: np.ndarray, y_pred: np.ndarray, cost_ratio: float = 1.0) -> float:
    """Normalized expected operational cost per sample: E[1*FP + c*FN] / (1 + c)."""
    c = max(float(cost_ratio), 1e-6)
    fp_rate_total = float(np.mean((y_true == 0) & (y_pred == 1)))
    fn_rate_total = float(np.mean((y_true == 1) & (y_pred == 0)))
    return float((fp_rate_total + c * fn_rate_total) / (1.0 + c))


@dataclass
class AdaptationResult:
    tau_adapted: float
    tau_source: float
    action: str  # KEEP_NO_SHIFT | ABSTAIN_UNPROVEN | ADAPT_UP | ADAPT_DOWN
    n_reviews: int
    n_anomalies_found: int
    n_normals_found: int
    runtime_ms: float
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass
class StreamResult:
    delta_ba_pp: float
    delta_fpr_pp: float
    delta_fnr_pp: float
    delta_rbal_pp: float
    delta_lop_pp: float
    ba_stream_pp: float
    ba_frozen_pp: float
    fpr_pp: float
    fnr_pp: float
    rbal_pp: float
    lop_pp: float
    n_reviews: int
    n_anomalies_found: int
    n_normals_found: int
    n_batches: int
    n_keep_batches: int
    n_adapt_up_events: int
    n_adapt_down_events: int
    n_abstain_events: int
    n_trigger_events: int
    n_rollback_events: int
    final_action: str
    runtime_ms: float


def resolve_action(tau_adapted: float, tau_source: float, proven_no_shift: bool = False) -> str:
    diff = float(tau_adapted) - float(tau_source)
    if abs(diff) <= 1e-12:
        return "KEEP_NO_SHIFT" if proven_no_shift else "ABSTAIN_UNPROVEN"
    return "ADAPT_UP" if diff > 0.0 else "ADAPT_DOWN"


class BaseDecisionAdaptor(ABC):
    """Unified interface for all baselines and candidate decision algorithms."""

    name: str = "base"

    @abstractmethod
    def adapt_pool(
        self,
        source_scores: np.ndarray,
        tau_source: float,
        unlabeled_scores: np.ndarray,
        oracle: BudgetedLabelOracle,
        cost_ratio: float = 1.0,
        objective: str = "balanced_risk",  # "balanced_risk" | "operational_cost"
        review_cost: float = 0.0,
        seed: int = 42,
        anchor_indices: list[int] | None = None,
    ) -> AdaptationResult:
        """Select a decision threshold using ONLY source_scores, unlabeled_scores, and oracle queries."""

    @abstractmethod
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
        """Run strictly causal online stream adaptation (must advance oracle visibility batch by batch)."""
