"""Deterministic split generation and entity manifest loading under SeedSequence(2026)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_manifest(repo_root: Path | None = None) -> pd.DataFrame:
    """Load dataset provenance registry, manifest_v2, and frozen protocol metadata."""
    root = repo_root or REPO_ROOT
    reg_path = root / "data" / "DATASET_PROVENANCE_REGISTRY.csv"
    proto_path = root / "configs" / "frozen_protocol_config.json"
    manifest_path = root / "data" / "manifest_v2.csv"

    if not reg_path.exists():
        raise FileNotFoundError(f"Missing provenance registry at {reg_path}")
    if not proto_path.exists():
        raise FileNotFoundError(f"Missing frozen protocol config at {proto_path}")
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing entity manifest at {manifest_path}")

    reg = pd.read_csv(reg_path).set_index("entity_id")
    with open(proto_path, "r", encoding="utf-8") as f:
        proto = json.load(f)
    ent_map = {e["entity_id"]: e for e in proto["entities"]}

    manifest = pd.read_csv(manifest_path)
    manifest["is_control"] = manifest["entity_id"].map(lambda x: bool(ent_map[x]["is_control"]))
    manifest["split_protocol"] = manifest["entity_id"].map(lambda x: str(ent_map[x]["split_protocol"]))
    manifest["protocol_category"] = manifest["entity_id"].map(lambda x: str(ent_map[x]["protocol_category"]))
    manifest["physical_source_id"] = manifest["entity_id"].map(reg["physical_source_id"])
    manifest["physical_source_name"] = manifest["entity_id"].map(reg["physical_source_name"])
    manifest["cluster_id"] = manifest["entity_id"].map(reg["cluster_id"])
    manifest["dataset"] = manifest["entity_id"].map(reg["dataset"])
    manifest["cache_file"] = manifest["entity_id"].map(reg["cache_rel_path"])
    return manifest


def spawn_entity_seeds(manifest: pd.DataFrame, master_seed: int = 2026) -> dict[str, np.random.SeedSequence]:
    """Deterministically derive per-entity SeedSequence objects matching the frozen protocol."""
    master_ss = np.random.SeedSequence(master_seed)
    ent_seeds = master_ss.spawn(len(manifest))
    return {str(row["entity_id"]): ent_seeds[idx] for idx, (_, row) in enumerate(manifest.iterrows())}


def build_feedback_eval_split(
    data: Any,
    split_protocol: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct target feedback pool and hidden evaluation split without label leakage."""
    if split_protocol == "IID_IMAGE_SPLIT":
        s_g = np.array(data["s_good"], copy=True)
        s_b = np.array(data["s_bad"], copy=True)
        n_g, n_b = len(s_g), len(s_b)
        perm_g = rng.permutation(n_g)
        perm_b = rng.permutation(n_b)
        split_g = min(n_g - 4, max(4, min(n_g // 4, 24)))
        split_b = min(n_b - 4, max(2, min(n_b // 2, 4 if n_b <= 15 else 6)))
        s_feed = np.concatenate([s_g[perm_g[:split_g]], s_b[perm_b[:split_b]]])
        y_feed = np.concatenate([np.zeros(split_g, dtype=int), np.ones(split_b, dtype=int)])
        perm_f = rng.permutation(len(s_feed))
        s_feed, y_feed = s_feed[perm_f], y_feed[perm_f]
        s_eval = np.concatenate([s_g[perm_g[split_g:]], s_b[perm_b[split_b:]]])
        y_eval = np.concatenate([np.zeros(n_g - split_g, dtype=int), np.ones(n_b - split_b, dtype=int)])
        return s_feed, y_feed, s_eval, y_eval
    if split_protocol == "CHRONOLOGICAL_BLOCK_SPLIT":
        s_st = np.array(data["s_stream"], copy=True)
        y_st = np.array(data["y_stream"], copy=True)
        cut = len(s_st) // 2
        purge = 5
        return s_st[:cut], y_st[:cut], s_st[cut + purge :], y_st[cut + purge :]
    if split_protocol == "DISJOINT_RUN_SPLIT":
        s_st = np.array(data["s_stream"], copy=True)
        y_st = np.array(data["y_stream"], copy=True)
        rids = np.array(data["run_ids"], copy=True)
        uniq = np.unique(rids)
        perm_u = rng.permutation(uniq)
        half = len(perm_u) // 2
        feed_runs = set(perm_u[:half].tolist())
        mask_f = np.isin(rids, list(feed_runs))
        return s_st[mask_f], y_st[mask_f], s_st[~mask_f], y_st[~mask_f]
    raise ValueError(f"Unknown split_protocol: {split_protocol}")
