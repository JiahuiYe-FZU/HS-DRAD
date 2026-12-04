"""Single-Source-of-Truth metric calculation, hierarchical aggregation, and invariant checks.

Hierarchical metric calculation ensuring entity-level worst_run and CVaR10 were
arithmetically averaged across entities, creating mathematically impossible tables
(e.g., run_harm_pct > 10% with positive CVaR10).

Definitions & Edge-Case Rules:
- Single-run harm: delta_ba_pp < -HARM_EPS_PP (-1e-4 pp).
- Adaptation flag: abs(tau_adapted - tau_source) > ADAPT_EPS (1e-12).
- Exact finite-sample CVaR_{alpha} (Rockafellar & Uryasev 2002 continuous mass):
  Given sorted ascending run outcomes x_(1) <= x_(2) <= ... <= x_(N) (N >= 1),
  alpha = 0.10:
    * If alpha * N <= 1.0 (small sample N <= 10):
        CVaR_10(x) = x_(1) = worst_run(x).
    * Otherwise (N > 10):
        Let k = floor(alpha * N) >= 1 and r = alpha * N - k in [0, 1).
        CVaR_10(x) = (sum_{i=1..k} x_(i) + r * x_(k+1)) / (alpha * N).
  This definition is strictly coherent, invariant to zero-ties beyond the alpha
  probability mass, and satisfies all ordering & harm invariants for every N >= 1.
"""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import pandas as pd

HARM_EPS_PP: float = 1e-4
ADAPT_EPS: float = 1e-12
CVAR_ALPHA: float = 0.10
INVARIANT_TOL: float = 1e-12


def calc_confusion_and_rates(
    y_true: np.ndarray,
    scores: np.ndarray,
    tau: float,
    cost_ratio: float = 1.0,
) -> dict[str, float]:
    """Compute raw classification rates and operational loss from ground truth and scores."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=np.float64)
    preds = (s > float(tau)).astype(int)

    tp = int(np.sum((preds == 1) & (y == 1)))
    fp = int(np.sum((preds == 1) & (y == 0)))
    tn = int(np.sum((preds == 0) & (y == 0)))
    fn = int(np.sum((preds == 0) & (y == 1)))

    n_neg = fp + tn
    n_pos = fn + tp
    n_tot = n_neg + n_pos

    fpr = (fp / float(n_neg)) if n_neg > 0 else 0.0
    fnr = (fn / float(n_pos)) if n_pos > 0 else 0.0
    ba = 1.0 - 0.5 * (fpr + fnr)

    c_r = max(float(cost_ratio), 1e-6)
    w_fp = 1.0 / (1.0 + c_r)
    w_fn = c_r / (1.0 + c_r)
    rbal = w_fp * fpr + w_fn * fnr

    rho = (n_pos / float(n_tot)) if n_tot > 0 else 0.0
    lop = ((1.0 - rho) * fpr + c_r * rho * fnr) / (1.0 + c_r)

    return {
        "ba_pp": ba * 100.0,
        "fpr_pp": fpr * 100.0,
        "fnr_pp": fnr * 100.0,
        "rbal_pp": rbal * 100.0,
        "lop_pp": lop * 100.0,
        "rho": rho,
        "n_pos": float(n_pos),
        "n_neg": float(n_neg),
    }


def compute_run_metrics_from_raw(
    y_eval: np.ndarray,
    s_eval: np.ndarray,
    tau_adapted: float,
    tau_source: float,
    cost_ratio: float,
    n_reviews: int,
) -> dict[str, float]:
    """Compute all single-run metrics directly from raw scores and labels."""
    cand = calc_confusion_and_rates(y_eval, s_eval, tau_adapted, cost_ratio=cost_ratio)
    frozen = calc_confusion_and_rates(y_eval, s_eval, tau_source, cost_ratio=cost_ratio)

    delta_ba_pp = cand["ba_pp"] - frozen["ba_pp"]
    delta_rbal_pp = frozen["rbal_pp"] - cand["rbal_pp"]
    delta_lop_pp = frozen["lop_pp"] - cand["lop_pp"]

    return {
        "ba_pp": cand["ba_pp"],
        "delta_ba_pp": delta_ba_pp,
        "fpr_pp": cand["fpr_pp"],
        "fnr_pp": cand["fnr_pp"],
        "rbal_pp": cand["rbal_pp"],
        "delta_rbal_pp": delta_rbal_pp,
        "lop_pp": cand["lop_pp"],
        "delta_lop_pp": delta_lop_pp,
        "harm": 1.0 if delta_ba_pp < -HARM_EPS_PP else 0.0,
        "adapted": 1.0 if abs(float(tau_adapted) - float(tau_source)) > ADAPT_EPS else 0.0,
        "reviews": float(n_reviews),
        "tau_source": float(tau_source),
        "tau_adapted": float(tau_adapted),
    }


def calc_cvar_exact(values: np.ndarray, alpha: float = CVAR_ALPHA) -> float:
    """Exact Rockafellar-Uryasev finite-sample CVaR_{alpha} (lower tail expectation).

    For sorted x_(1) <= ... <= x_(N):
      - If N == 0: returns 0.0.
      - If alpha * N <= 1.0 (N <= 10 for alpha=0.10): returns x_(1) = min(x).
      - Else: k = floor(alpha * N), r = alpha * N - k,
        returns (sum_{i=1..k} x_(i) + r * x_(k+1)) / (alpha * N).
    """
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return 0.0
    if not (0.0 < alpha <= 1.0):
        raise ValueError(f"alpha must be in (0, 1], got {alpha}")
    x = np.sort(arr)
    mass = alpha * float(n)
    if mass <= 1.0 + 1e-12:
        return float(x[0])
    k = int(math.floor(mass))
    r = mass - float(k)
    total = float(np.sum(x[:k]))
    if r > 1e-12 and k < n:
        total += r * float(x[k])
    return float(total / mass)


def calc_cvar_ceil(values: np.ndarray, alpha: float = CVAR_ALPHA) -> float:
    """Discrete ceiling-count tail mean (mean of worst ceil(alpha * N) runs)."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return 0.0
    x = np.sort(arr)
    k = max(1, min(n, int(math.ceil(alpha * float(n) - 1e-12))))
    return float(np.mean(x[:k]))


def calc_cvar_percentile_le(values: np.ndarray, alpha: float = CVAR_ALPHA) -> float:
    """Reference percentile-threshold tail mean (mean of values <= np.percentile(x, 100*alpha))."""
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return 0.0
    q = float(np.percentile(arr, 100.0 * alpha))
    tail = arr[arr <= q + 1e-12]
    return float(np.mean(tail)) if len(tail) > 0 else q


def _agg_single_run_group(g: pd.DataFrame) -> dict[str, float]:
    dba = g["delta_ba_pp"].to_numpy(dtype=np.float64)
    harm = (dba < -HARM_EPS_PP).astype(np.float64)
    adapted = g["adapted"].to_numpy(dtype=np.float64)
    n_runs = int(len(dba))
    n_harm = int(np.sum(harm))
    n_adapt = int(np.sum(adapted))
    harm_given_adapt = float(np.sum(harm[adapted > 0.5])) if n_adapt > 0 else 0.0

    worst_run = float(np.min(dba)) if n_runs > 0 else 0.0
    cvar10 = calc_cvar_exact(dba, alpha=CVAR_ALPHA)
    cvar10_ceil = calc_cvar_ceil(dba, alpha=CVAR_ALPHA)
    cvar10_pct_le = calc_cvar_percentile_le(dba, alpha=CVAR_ALPHA)

    out = {
        "n_runs": n_runs,
        "ba_pp": float(g["ba_pp"].mean()) if "ba_pp" in g else float(g["ba_stream_pp"].mean()),
        "delta_ba_pp": float(np.mean(dba)),
        "fpr_pp": float(g["fpr_pp"].mean()),
        "fnr_pp": float(g["fnr_pp"].mean()),
        "lop_pp": float(g["lop_pp"].mean()),
        "delta_lop_pp": float(g["delta_lop_pp"].mean()),
        "harm_count": n_harm,
        "adapt_count": n_adapt,
        "run_harm_pct": float(np.mean(harm)) * 100.0,
        "cond_harm_pct": (harm_given_adapt / float(n_adapt) * 100.0) if n_adapt > 0 else 0.0,
        "adjust_rate_pct": float(np.mean(adapted)) * 100.0,
        "worst_run_pp": worst_run,
        "cvar10_pp": cvar10,
        "cvar10_ceil_pp": cvar10_ceil,
        "cvar10_pct_le_pp": cvar10_pct_le,
        "mean_reviews": float(g["reviews"].mean()),
        "mean_runtime_ms": float(g["runtime_ms"].mean()),
    }
    if "rbal_pp" in g:
        out["rbal_pp"] = float(g["rbal_pp"].mean())
    if "delta_rbal_pp" in g:
        out["delta_rbal_pp"] = float(g["delta_rbal_pp"].mean())
    if "triggers" in g:
        trig = g["triggers"].to_numpy(dtype=np.float64)
        out["mean_triggers"] = float(np.mean(trig))
        out["trigger_rate_pct"] = float(np.mean(trig > 0.0)) * 100.0
    if "rollbacks" in g:
        out["mean_rollbacks"] = float(g["rollbacks"].mean())
    if "ms_per_batch" in g:
        out["ms_per_batch"] = float(g["ms_per_batch"].mean())
    return out


def aggregate_run_level(df_runs: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    """Aggregate raw per-run metrics strictly on the full run population of each group."""
    rows: list[dict[str, float | str | bool | int]] = []
    if not group_cols:
        row = _agg_single_run_group(df_runs)
        rows.append(row)
        return pd.DataFrame(rows)

    for keys, g in df_runs.groupby(group_cols, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row: dict[str, float | str | bool | int] = dict(zip(group_cols, keys))
        row.update(_agg_single_run_group(g))
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate_entity_level(df_runs: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    """Aggregate first to entity_id, then compute entity-level metrics (explicitly labeled).

    Includes entity_harm_pct (fraction of entities with mean delta_ba < -1e-4) and
    legacy_mean_entity_* columns for audit compatibility.
    """
    ent_group = list(dict.fromkeys(group_cols + ["entity_id"]))
    df_ent = aggregate_run_level(df_runs, ent_group)

    rows: list[dict[str, float | str | bool | int]] = []
    for keys, g in df_ent.groupby(group_cols, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row: dict[str, float | str | bool | int] = dict(zip(group_cols, keys))
        ent_dba = g["delta_ba_pp"].to_numpy(dtype=np.float64)
        row.update({
            "n_entities": int(len(g)),
            "entity_mean_delta_ba_pp": float(np.mean(ent_dba)),
            "entity_mean_delta_lop_pp": float(g["delta_lop_pp"].mean()),
            "entity_harm_count": int(np.sum(ent_dba < -HARM_EPS_PP)),
            "entity_harm_pct": float(np.mean(ent_dba < -HARM_EPS_PP)) * 100.0,
            "worst_entity_mean_pp": float(np.min(ent_dba)),
            "cvar10_entity_mean_pp": calc_cvar_exact(ent_dba, alpha=CVAR_ALPHA),
            # Entity-level reference quantities:
            "legacy_mean_entity_worst_run_pp": float(g["worst_run_pp"].mean()),
            "legacy_mean_entity_cvar10_ceil_pp": float(g["cvar10_ceil_pp"].mean()),
        })
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate_dataset_complete(df_runs: pd.DataFrame, extra_group_cols: Iterable[str] = ()) -> pd.DataFrame:
    """Combine run-population and entity-level metrics cleanly without conflating levels."""
    gcols = list(dict.fromkeys(list(extra_group_cols) + ["dataset", "method"]))
    if "is_control" in df_runs.columns and "is_control" not in gcols:
        gcols = list(extra_group_cols) + ["dataset", "is_control", "method"]
    df_run_agg = aggregate_run_level(df_runs, gcols)
    df_ent_agg = aggregate_entity_level(df_runs, gcols)
    merged = df_run_agg.merge(df_ent_agg, on=gcols, validate="one_to_one")
    return merged


def aggregate_source17_level(df_runs: pd.DataFrame, extra_group_cols: Iterable[str] = ()) -> pd.DataFrame:
    """Compute canonical 17-physical-source macro averages alongside pooled run-level risk."""
    main = df_runs[~df_runs["is_control"]].copy() if "is_control" in df_runs.columns else df_runs.copy()
    prefix = list(extra_group_cols)
    src_cols = prefix + ["method", "physical_source_id"]
    ent_cols = prefix + ["method", "physical_source_id", "entity_id"]

    # First entity means within each physical source (equal entity weight within physical source)
    df_ent = aggregate_run_level(main, ent_cols)
    df_src = df_ent.groupby(src_cols, as_index=False)[
        ["ba_pp", "delta_ba_pp", "fpr_pp", "fnr_pp", "lop_pp", "delta_lop_pp", "run_harm_pct", "adjust_rate_pct", "mean_reviews", "mean_runtime_ms"]
    ].mean()

    grp_cols = prefix + ["method"]
    # Macro average across 17 physical sources
    rows: list[dict[str, float | str | int]] = []
    for keys, g_src in df_src.groupby(grp_cols, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row: dict[str, float | str | int] = dict(zip(grp_cols, keys))
        src_dba = g_src["delta_ba_pp"].to_numpy(dtype=np.float64)

        # Corresponding pooled runs for this group
        mask = pd.Series(True, index=main.index)
        for col, val in zip(grp_cols, keys):
            mask &= (main[col] == val)
        g_runs = main[mask]
        pooled = _agg_single_run_group(g_runs)

        # Entity harm in this group
        mask_e = pd.Series(True, index=df_ent.index)
        for col, val in zip(grp_cols, keys):
            mask_e &= (df_ent[col] == val)
        g_ent = df_ent[mask_e]
        ent_harm_pct = float(np.mean(g_ent["delta_ba_pp"].to_numpy(dtype=np.float64) < -HARM_EPS_PP)) * 100.0

        row.update({
            "n_sources": int(len(g_src)),
            "n_entities": int(len(g_ent)),
            "n_runs": int(pooled["n_runs"]),
            "src17_delta_ba_pp": float(np.mean(src_dba)),
            "src17_delta_lop_pp": float(g_src["delta_lop_pp"].mean()),
            "src17_macro_harm_pct": float(g_src["run_harm_pct"].mean()),
            "src17_worst_source_pp": float(np.min(src_dba)),
            "src17_cvar10_source_pp": calc_cvar_exact(src_dba, alpha=CVAR_ALPHA),
            "src17_mean_reviews": float(g_src["mean_reviews"].mean()),
            "src17_mean_runtime_ms": float(g_src["mean_runtime_ms"].mean()),
            "pooled_delta_ba_pp": float(pooled["delta_ba_pp"]),
            "pooled_delta_lop_pp": float(pooled["delta_lop_pp"]),
            "pooled_run_harm_pct": float(pooled["run_harm_pct"]),
            "pooled_cond_harm_pct": float(pooled["cond_harm_pct"]),
            "pooled_worst_run_pp": float(pooled["worst_run_pp"]),
            "pooled_cvar10_pp": float(pooled["cvar10_pp"]),
            "pooled_adjust_rate_pct": float(pooled["adjust_rate_pct"]),
            "pooled_mean_reviews": float(pooled["mean_reviews"]),
            "pooled_mean_runtime_ms": float(pooled["mean_runtime_ms"]),
            "entity_harm_pct": ent_harm_pct,
        })
        rows.append(row)
    return pd.DataFrame(rows)


def check_metric_invariants(
    df_runs: pd.DataFrame,
    df_agg: pd.DataFrame,
    group_cols: list[str],
    tol: float = 1e-9,
) -> list[str]:
    """Verify all mathematical invariants between raw run table and aggregated summary."""
    violations: list[str] = []
    recomputed = aggregate_run_level(df_runs, group_cols)
    if len(recomputed) != len(df_agg):
        violations.append(f"Row count mismatch: expected {len(recomputed)}, got {len(df_agg)}")
        return violations

    if group_cols:
        merged = df_agg.merge(recomputed, on=group_cols, suffixes=("", "_re"))
    else:
        merged = df_agg.copy()
        for col in recomputed.columns:
            merged[f"{col}_re"] = recomputed[col].values

    check_cols = [
        "n_runs", "ba_pp", "delta_ba_pp", "fpr_pp", "fnr_pp", "lop_pp", "delta_lop_pp",
        "run_harm_pct", "cond_harm_pct", "adjust_rate_pct", "worst_run_pp", "cvar10_pp", "mean_reviews",
    ]
    for idx, r in merged.iterrows():
        lbl = tuple(r[c] for c in group_cols) if group_cols else f"row_{idx}"
        for c in check_cols:
            if abs(float(r[c]) - float(r[f"{c}_re"])) > tol:
                violations.append(f"{lbl}: column {c} mismatch ({r[c]} vs {r[f'{c}_re']})")

        rh = float(r["run_harm_pct"])
        wr = float(r["worst_run_pp"])
        cv = float(r["cvar10_pp"])
        mu = float(r["delta_ba_pp"])
        adj = float(r["adjust_rate_pct"])

        if not (-1e-9 <= rh <= 100.0 + 1e-9):
            violations.append(f"{lbl}: run_harm_pct out of bounds: {rh}")
        if not (-1e-9 <= adj <= 100.0 + 1e-9):
            violations.append(f"{lbl}: adjust_rate_pct out of bounds: {adj}")
        if rh > 0.0 and not (wr < -HARM_EPS_PP + INVARIANT_TOL):
            violations.append(f"{lbl}: harm={rh:.4f}% > 0 but worst_run={wr:.6f} >= -{HARM_EPS_PP}")
        if rh >= 10.0 - 1e-9 and not (cv < -HARM_EPS_PP + INVARIANT_TOL):
            violations.append(f"{lbl}: harm={rh:.4f}% >= 10% but cvar10={cv:.6f} >= -{HARM_EPS_PP}")
        if wr > cv + INVARIANT_TOL:
            violations.append(f"{lbl}: worst_run={wr:.6f} > cvar10={cv:.6f}")
        if cv > mu + 1e-7:
            violations.append(f"{lbl}: cvar10={cv:.6f} > mean={mu:.6f}")

    return violations


def assert_metric_invariants(
    df_runs: pd.DataFrame,
    df_agg: pd.DataFrame,
    group_cols: list[str],
    tol: float = 1e-9,
) -> None:
    """Assert zero metric invariant violations."""
    violations = check_metric_invariants(df_runs, df_agg, group_cols, tol=tol)
    if violations:
        raise AssertionError("Metric invariant violations detected:\n" + "\n".join(violations[:20]))
