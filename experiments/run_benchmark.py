"""Unified benchmark runner for HS-DRAD, baselines, and single-factor ablations.

Supports offline static evaluation, control benchmarks, budget sweeps,
asymmetric cost-ratio sweeps, and predict-before-observe streaming tracks.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import inspect
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from baselines.interface import BaseDecisionAdaptor, BudgetedLabelOracle
from evaluation.metrics_integrity import HARM_EPS_PP, calc_cvar_exact, compute_run_metrics_from_raw
from evaluation.splits import build_feedback_eval_split, load_manifest, spawn_entity_seeds

METHOD_REGISTRY: dict[str, tuple[str, str, str]] = {
    "hs_drad": ("hs_drad.candidate_neon", "CandidateNeonAdaptor", "candidate_neon"),
    "frozen": ("baselines.baselines", "FrozenBaseline", "frozen"),
    "simple_bayes": ("baselines.baselines", "SimpleBayesianBinningBaseline", "simple_bayes_bin_psafe"),
    "isotonic": ("baselines.public_baselines", "IsotonicBayesBaseline", "iso_cal_bayes"),
    "almeida": ("baselines.public_baselines", "AlmeidaCOPA25LTTBaseline", "almeida_copa25_ltt_heuristic"),
    "sun": ("baselines.public_baselines", "SunICML24CSBaseline", "sun_icml24_cs"),
    "abl_no_orient": ("hs_drad.ablations_neon", "AblNoOrientAdaptor", "abl_no_orient"),
    "abl_legendre_basis": ("hs_drad.ablations_neon", "AblLegendreBasisAdaptor", "abl_legendre_basis"),
    "abl_no_null_scale": ("hs_drad.ablations_neon", "AblNoNullScaleAdaptor", "abl_no_null_scale"),
    "abl_no_bootstrap": ("hs_drad.ablations_neon", "AblNoBootstrapAdaptor", "abl_no_bootstrap"),
    "abl_risk_neutral": ("hs_drad.ablations_neon", "AblRiskNeutralAdaptor", "abl_risk_neutral"),
    "abl_stratified_query": ("hs_drad.ablations_neon", "AblStratifiedQueryAdaptor", "abl_stratified_query"),
    "abl_smw_voi_query": ("hs_drad.ablations_neon", "AblSMWVoIQueryAdaptor", "abl_smw_voi_query"),
    "abl_no_ccnqt": ("hs_drad.ablations_neon", "AblNoCCNQTAdaptor", "abl_no_ccnqt"),
    "abl_no_op_guard": ("hs_drad.ablations_neon", "AblNoOpGuardAdaptor", "abl_no_op_guard"),
    "abl_stream_oriented": ("hs_drad.ablations_neon", "AblStreamOrientedAdaptor", "abl_stream_oriented"),
    "abl_stream_no_null_gate": ("hs_drad.ablations_neon", "AblStreamNoNullGateAdaptor", "abl_stream_no_null_gate"),
    "abl_stream_no_op_guard": ("hs_drad.ablations_neon", "AblStreamNoOpGuardAdaptor", "abl_stream_no_op_guard"),
}


def resolve_method(method_key: str) -> tuple[type, dict[str, Any]]:
    if method_key not in METHOD_REGISTRY:
        raise ValueError(f"Unknown method '{method_key}'. Available: {sorted(METHOD_REGISTRY.keys())}")
    mod_name, cls_name, canonical_name = METHOD_REGISTRY[method_key]
    mod = importlib.import_module(mod_name)
    cls_obj = getattr(mod, cls_name)
    source_path = Path(inspect.getfile(cls_obj)).resolve()
    sha = hashlib.sha256(source_path.read_bytes()).hexdigest()
    meta = {
        "loaded_module": mod_name,
        "loaded_class": cls_name,
        "loaded_source_sha256": sha,
        "method_version": str(getattr(cls_obj, "version", "baseline")),
        "method_name": canonical_name,
    }
    return cls_obj, meta


def evaluate_single_entity(
    erow: dict[str, Any],
    adaptor_factory: Callable[[], BaseDecisionAdaptor],
    method_name: str,
    method_meta: dict[str, Any],
    n_runs: int = 12,
    budget: int = 16,
    cost_ratio: float = 1.0,
    ent_seed: int = 2026,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cache_path = REPO_ROOT / str(erow["cache_file"])
    data = np.load(cache_path, allow_pickle=False)
    s_src = np.array(data["s_src"], copy=True)

    ss = np.random.SeedSequence(ent_seed)
    child_seeds = ss.spawn(n_runs)
    run_records: list[dict[str, Any]] = []

    for r_idx in range(n_runs):
        rng = np.random.default_rng(child_seeds[r_idx])
        s_feed, y_feed, s_eval, y_eval = build_feedback_eval_split(data, str(erow["split_protocol"]), rng)
        oracle = BudgetedLabelOracle(scores=s_feed, labels=np.array(y_feed, copy=True), max_budget=budget)
        adaptor = adaptor_factory()
        tau_frozen = float(np.quantile(s_src, 0.95))
        r_seed = int(child_seeds[r_idx].generate_state(1)[0])

        t_start = time.perf_counter()
        res = adaptor.adapt_pool(
            source_scores=s_src,
            tau_source=tau_frozen,
            unlabeled_scores=s_feed,
            oracle=oracle,
            cost_ratio=cost_ratio,
            seed=r_seed,
        )
        t_elapsed = (time.perf_counter() - t_start) * 1000.0
        assert oracle.queries_used <= budget
        tau = float(res.tau_adapted)
        assert np.isfinite(tau)

        metrics = compute_run_metrics_from_raw(
            y_eval=y_eval,
            s_eval=s_eval,
            tau_adapted=tau,
            tau_source=float(res.tau_source),
            cost_ratio=cost_ratio,
            n_reviews=int(oracle.queries_used),
        )
        run_records.append(
            {
                "entity_id": erow["entity_id"],
                "dataset": erow["dataset"],
                "physical_source_id": erow["physical_source_id"],
                "cluster_id": erow["cluster_id"],
                "is_control": erow["is_control"],
                "method": method_name,
                "run_id": r_idx,
                "seed": r_seed,
                "budget": budget,
                "cost_ratio": cost_ratio,
                "threshold": tau,
                "tau_frozen": float(res.tau_source),
                "n_reviews": int(oracle.queries_used),
                "runtime_ms": float(t_elapsed),
                "loaded_source_sha256": method_meta["loaded_source_sha256"],
                "method_version": method_meta["method_version"],
                **metrics,
            }
        )

    df_runs = pd.DataFrame(run_records)
    ent_summary = {
        "entity_id": erow["entity_id"],
        "dataset": erow["dataset"],
        "physical_source_id": erow["physical_source_id"],
        "cluster_id": erow["cluster_id"],
        "is_control": erow["is_control"],
        "method": method_name,
        "n_runs": n_runs,
        "budget": budget,
        "cost_ratio": cost_ratio,
        "ba_pp": float(df_runs["ba_pp"].mean()),
        "delta_ba_pp": float(df_runs["delta_ba_pp"].mean()),
        "fpr_pp": float(df_runs["fpr_pp"].mean()),
        "fnr_pp": float(df_runs["fnr_pp"].mean()),
        "lop_pp": float(df_runs["lop_pp"].mean()),
        "delta_lop_pp": float(df_runs["delta_lop_pp"].mean()),
        "run_harm_pct": float(df_runs["harm"].mean() * 100.0),
        "adjust_rate_pct": float(df_runs["adapted"].mean() * 100.0),
        "worst_run_pp": float(df_runs["delta_ba_pp"].min()),
        "cvar10_pp": calc_cvar_exact(df_runs["delta_ba_pp"].to_numpy(), alpha=0.10),
        "mean_reviews": float(df_runs["n_reviews"].mean()),
        "mean_runtime_ms": float(df_runs["runtime_ms"].mean()),
    }
    return run_records, ent_summary


def evaluate_single_stream_entity(
    erow: dict[str, Any],
    adaptor_factory: Callable[[], BaseDecisionAdaptor],
    method_name: str,
    method_meta: dict[str, Any],
    n_runs: int = 3,
    budget: int = 16,
    batch_size: int = 16,
    cost_ratio: float = 1.0,
    ent_seed: int = 2026,
    max_steps: int = 15000,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cache_path = REPO_ROOT / str(erow["cache_file"])
    data = np.load(cache_path, allow_pickle=False)
    s_src = np.array(data["s_src"], copy=True, dtype=np.float64)
    tau_s = float(np.percentile(s_src, 95.0))
    s_st = np.array(data["s_stream"], copy=True, dtype=np.float64)[:max_steps]
    y_st = np.array(data["y_stream"], copy=True, dtype=int)[:max_steps]

    ss = np.random.SeedSequence(ent_seed)
    child_seeds = ss.spawn(n_runs)
    run_records: list[dict[str, Any]] = []

    for r_idx in range(n_runs):
        sd = int(child_seeds[r_idx].generate_state(1)[0])
        oracle = BudgetedLabelOracle(scores=s_st, labels=y_st, max_budget=budget, max_visible_idx=-1)
        adaptor = adaptor_factory()
        t0 = time.perf_counter()
        sr = adaptor.run_stream(
            source_scores=s_src,
            tau_source=tau_s,
            stream_scores=s_st,
            oracle=oracle,
            batch_size=batch_size,
            cost_ratio=cost_ratio,
            seed=sd,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        adapted_flag = 1.0 if (sr.n_adapt_up_events + sr.n_adapt_down_events > 0 or sr.final_action in ("ADAPT_UP", "ADAPT_DOWN")) else 0.0

        run_records.append(
            {
                "entity_id": erow["entity_id"],
                "dataset": erow["dataset"],
                "physical_source_id": erow["physical_source_id"],
                "cluster_id": erow["cluster_id"],
                "protocol_category": erow["protocol_category"],
                "is_control": False,
                "method": method_name,
                "run_id": r_idx,
                "seed": sd,
                "budget": budget,
                "cost_ratio": cost_ratio,
                "ba_pp": float(sr.ba_stream_pp),
                "delta_ba_pp": float(sr.delta_ba_pp),
                "fpr_pp": float(sr.fpr_pp),
                "fnr_pp": float(sr.fnr_pp),
                "lop_pp": float(sr.lop_pp),
                "delta_lop_pp": float(sr.delta_lop_pp),
                "harm": 1.0 if float(sr.delta_ba_pp) < -HARM_EPS_PP else 0.0,
                "adapted": adapted_flag,
                "n_reviews": float(sr.n_reviews),
                "triggers": float(sr.n_trigger_events),
                "rollbacks": float(sr.n_rollback_events),
                "runtime_ms": float(sr.runtime_ms if sr.runtime_ms > 0 else elapsed_ms),
                "final_action": str(sr.final_action),
                "loaded_source_sha256": method_meta["loaded_source_sha256"],
            }
        )

    df_runs = pd.DataFrame(run_records)
    ent_summary = {
        "entity_id": erow["entity_id"],
        "dataset": erow["dataset"],
        "physical_source_id": erow["physical_source_id"],
        "cluster_id": erow["cluster_id"],
        "is_control": False,
        "method": method_name,
        "n_runs": n_runs,
        "budget": budget,
        "cost_ratio": cost_ratio,
        "ba_pp": float(df_runs["ba_pp"].mean()),
        "delta_ba_pp": float(df_runs["delta_ba_pp"].mean()),
        "fpr_pp": float(df_runs["fpr_pp"].mean()),
        "fnr_pp": float(df_runs["fnr_pp"].mean()),
        "lop_pp": float(df_runs["lop_pp"].mean()),
        "delta_lop_pp": float(df_runs["delta_lop_pp"].mean()),
        "run_harm_pct": float(df_runs["harm"].mean() * 100.0),
        "adjust_rate_pct": float(df_runs["adapted"].mean() * 100.0),
        "worst_run_pp": float(df_runs["delta_ba_pp"].min()),
        "cvar10_pp": calc_cvar_exact(df_runs["delta_ba_pp"].to_numpy(), alpha=0.10),
        "mean_reviews": float(df_runs["n_reviews"].mean()),
        "mean_runtime_ms": float(df_runs["runtime_ms"].mean()),
    }
    return run_records, ent_summary


def run_single_config(
    cls_obj: type,
    method_meta: dict[str, Any],
    mode: str,
    dataset: str | None,
    source: str | None,
    budget: int,
    cost_ratio: float,
    n_runs: int,
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(REPO_ROOT)
    ent_seed_map = spawn_entity_seeds(manifest, master_seed=2026)
    is_stream = False

    if mode == "smoke":
        selected = manifest[~manifest["is_control"]].head(1)
        selected_ctrl = manifest[manifest["is_control"]].head(1)
        subset = pd.concat([selected, selected_ctrl], ignore_index=True)
        runs_per_ent = min(2, n_runs)
    elif mode == "single_dataset":
        if not dataset:
            raise ValueError("--dataset is required for single_dataset mode")
        subset = manifest[manifest["dataset"] == dataset].copy()
        if subset.empty:
            raise ValueError(f"No entities found for dataset={dataset}")
        runs_per_ent = n_runs
    elif mode == "single_source":
        if not source:
            raise ValueError("--source is required for single_source mode")
        subset = manifest[manifest["physical_source_id"] == source].copy()
        if subset.empty:
            raise ValueError(f"No entities found for source={source}")
        runs_per_ent = n_runs
    elif mode == "full_static":
        subset = manifest[~manifest["is_control"]].copy()
        runs_per_ent = n_runs
    elif mode == "controls":
        subset = manifest[manifest["is_control"]].copy()
        runs_per_ent = n_runs
    elif mode == "real_stream":
        subset = manifest[manifest["protocol_category"] == "REAL_CONTINUOUS_STREAM"].copy()
        runs_per_ent = min(3, n_runs) if n_runs == 12 else n_runs
        is_stream = True
    elif mode == "constructed_stream":
        subset = manifest[manifest["protocol_category"] == "CONSTRUCTED_TEMPORAL_STREAM"].copy()
        runs_per_ent = min(3, n_runs) if n_runs == 12 else n_runs
        is_stream = True
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    method_name = method_meta["method_name"]
    all_runs: list[dict[str, Any]] = []
    all_ents: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for i, (_, erow) in enumerate(subset.iterrows()):
        e_dict = erow.to_dict()
        e_seed = int(ent_seed_map[str(erow["entity_id"])].generate_state(1)[0])
        if is_stream:
            runs, ent_sum = evaluate_single_stream_entity(
                e_dict, lambda: cls_obj(), method_name, method_meta, runs_per_ent, budget, 16, cost_ratio, e_seed
            )
        else:
            runs, ent_sum = evaluate_single_entity(
                e_dict, lambda: cls_obj(), method_name, method_meta, runs_per_ent, budget, cost_ratio, e_seed
            )
        all_runs.extend(runs)
        all_ents.append(ent_sum)
        if (i + 1) % 25 == 0 or (i + 1) == len(subset):
            print(f"[{i+1}/{len(subset)}] entities completed ({erow['entity_id']})")

    elapsed = time.perf_counter() - t0
    df_runs = pd.DataFrame(all_runs)
    df_ents = pd.DataFrame(all_ents)

    tag = f"{method_name}_{mode}_b{budget}_c{str(cost_ratio).replace('.', '_')}"
    df_runs.to_csv(out_dir / f"{tag}_runs.csv", index=False)
    df_ents.to_csv(out_dir / f"{tag}_entities.csv", index=False)

    main_ents = df_ents[~df_ents["is_control"]]
    if not main_ents.empty:
        src_agg = (
            main_ents.groupby("physical_source_id")
            .agg(
                dataset=("dataset", "first"),
                n_entities=("entity_id", "count"),
                delta_ba_pp=("delta_ba_pp", "mean"),
                delta_lop_pp=("delta_lop_pp", "mean"),
                run_harm_pct=("run_harm_pct", "mean"),
                worst_run_pp=("worst_run_pp", "min"),
                mean_reviews=("mean_reviews", "mean"),
                mean_runtime_ms=("mean_runtime_ms", "mean"),
            )
            .reset_index()
        )
        src_agg.to_csv(out_dir / f"{tag}_source17.csv", index=False)
        macro_dba = float(src_agg["delta_ba_pp"].mean())
        macro_dlop = float(src_agg["delta_lop_pp"].mean())
        macro_harm = float(src_agg["run_harm_pct"].mean())
    else:
        macro_dba = float(df_ents["delta_ba_pp"].mean())
        macro_dlop = float(df_ents["delta_lop_pp"].mean())
        macro_harm = float(df_ents["run_harm_pct"].mean())

    meta = {
        "method": method_name,
        "mode": mode,
        "budget": budget,
        "cost_ratio": cost_ratio,
        "entities_count": int(len(subset)),
        "runs_per_ent": int(runs_per_ent),
        "total_time_s": float(elapsed),
        "macro_delta_ba_pp": macro_dba,
        "macro_delta_lop_pp": macro_dlop,
        "macro_run_harm_pct": macro_harm,
        "provenance": method_meta,
    }
    (out_dir / f"{tag}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"[DONE] {tag} | time={elapsed:.2f}s | macro_delta_BA={macro_dba:+.4f} pp | "
        f"macro_delta_Lop={macro_dlop:+.4f} pp | macro_harm={macro_harm:.2f}%"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="HS-DRAD Unified Benchmark Runner")
    parser.add_argument("--method", type=str, default="hs_drad", choices=sorted(METHOD_REGISTRY.keys()))
    parser.add_argument(
        "--mode",
        type=str,
        default="smoke",
        choices=[
            "smoke",
            "single_dataset",
            "single_source",
            "full_static",
            "controls",
            "budget_sweep",
            "cost_sweep",
            "real_stream",
            "constructed_stream",
        ],
    )
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--source", type=str, default=None)
    parser.add_argument("--budget", type=int, default=16)
    parser.add_argument("--cost_ratio", type=float, default=1.0)
    parser.add_argument("--n_runs", type=int, default=12)
    parser.add_argument("--output_dir", type=str, default="outputs/benchmark")
    args = parser.parse_args()

    cls_obj, method_meta = resolve_method(args.method)
    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir

    if args.mode == "budget_sweep":
        for bud in [4, 8, 12, 16, 20]:
            run_single_config(cls_obj, method_meta, "full_static", args.dataset, args.source, bud, args.cost_ratio, args.n_runs, out_dir)
    elif args.mode == "cost_sweep":
        for cr in [0.2, 0.5, 1.0, 2.0, 5.0]:
            run_single_config(cls_obj, method_meta, "full_static", args.dataset, args.source, args.budget, cr, args.n_runs, out_dir)
    else:
        run_single_config(cls_obj, method_meta, args.mode, args.dataset, args.source, args.budget, args.cost_ratio, args.n_runs, out_dir)


if __name__ == "__main__":
    main()
