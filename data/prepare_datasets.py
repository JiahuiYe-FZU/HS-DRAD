"""Dataset catalog and frozen-score cache verification utility.

Usage:
  python data/prepare_datasets.py --verify-cache
  python data/prepare_datasets.py --list-sources
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.splits import build_feedback_eval_split, load_manifest, spawn_entity_seeds


def list_sources() -> None:
    """Print official access URLs, citations, and upstream license notes for all 9 datasets."""
    catalog_path = REPO_ROOT / "configs" / "dataset_catalog.json"
    with open(catalog_path, "r", encoding="utf-8") as f:
        catalog = json.load(f)

    print("=== Frozen Anomaly Scorers ===")
    for k, desc in catalog["frozen_scorers"].items():
        print(f"  - {k}: {desc}")

    print("\n=== Benchmark Datasets (9 Public Benchmarks, 19 Physical Sources, 192 Entities) ===")
    for ds in catalog["datasets"]:
        print(f"\n[{ds['name']}] ({ds['role']}, {ds['physical_sources']} sources, {ds['entities']} entities)")
        print(f"  Split Protocol : {ds['split_protocol']}")
        print(f"  Frozen Scorers : {', '.join(ds['scorers'])}")
        print(f"  Official URL   : {ds['official_url']}")
        print(f"  Citation / DOI : {ds['citation']} | {ds['doi']}")
        print(f"  Upstream Terms : {ds['upstream_license_note']}")


def verify_cache(check_split_hashes: bool = True) -> None:
    """Verify all 192 frozen score .npz caches and optional split-manifest parity."""
    reg = pd.read_csv(REPO_ROOT / "data" / "DATASET_PROVENANCE_REGISTRY.csv")
    assert len(reg) == 192, f"Expected 192 entities in registry, found {len(reg)}"

    missing = []
    bad_keys = []
    size_mismatch = []
    required_keys = {"s_src", "s_stream", "y_stream", "run_ids", "s_good", "s_bad"}

    for _, row in reg.iterrows():
        p = REPO_ROOT / str(row["cache_rel_path"])
        if not p.exists():
            missing.append(str(p))
            continue
        with np.load(p, allow_pickle=False) as z:
            keys = set(z.files)
            if not required_keys.issubset(keys):
                bad_keys.append((row["entity_id"], sorted(keys)))
            if len(z["s_src"]) != int(row["n_source_samples"]):
                size_mismatch.append((row["entity_id"], "s_src", len(z["s_src"]), int(row["n_source_samples"])))
            if len(z["s_stream"]) != int(row["n_target_samples"]):
                size_mismatch.append((row["entity_id"], "s_stream", len(z["s_stream"]), int(row["n_target_samples"])))

    if missing or bad_keys or size_mismatch:
        raise RuntimeError(
            f"Cache verification failed: missing={len(missing)}, bad_keys={len(bad_keys)}, size_mismatch={len(size_mismatch)}"
        )
    print("[OK] Verified 192/192 frozen score .npz files (schemas and sample counts match registry).")

    if check_split_hashes:
        split_csv = REPO_ROOT / "results" / "raw" / "01_MATCHED_SPLIT_MANIFEST.csv"
        if split_csv.exists():
            df_split = pd.read_csv(split_csv)
            manifest = load_manifest(REPO_ROOT)
            seed_map = spawn_entity_seeds(manifest, master_seed=2026)
            reg_idx = reg.set_index("entity_id")

            checked = 0
            for _, erow in manifest.iterrows():
                eid = str(erow["entity_id"])
                p = REPO_ROOT / str(reg_idx.loc[eid, "cache_rel_path"])
                data = np.load(p, allow_pickle=False)
                s_src = np.array(data["s_src"], copy=True)
                src_hash = hashlib.sha256(s_src.tobytes()).hexdigest()
                sub = df_split[df_split["Entity ID"] == eid]
                if sub.empty:
                    raise RuntimeError(f"Entity {eid} missing from split manifest")
                if str(sub.iloc[0]["Source Hash"]) != src_hash:
                    raise RuntimeError(f"Source hash mismatch for {eid}")
                # Check run 0 feedback size parity
                e_seed = int(seed_map[eid].generate_state(1)[0])
                child_seeds = np.random.SeedSequence(e_seed).spawn(12)
                rng0 = np.random.default_rng(child_seeds[0])
                s_feed, _, s_eval, _ = build_feedback_eval_split(data, str(erow["split_protocol"]), rng0)
                row0 = sub[sub["Run ID"] == 0].iloc[0]
                if len(s_feed) != int(row0["Feedback Size"]) or len(s_eval) != int(row0["Evaluation Size"]):
                    raise RuntimeError(f"Split size mismatch on {eid} run 0")
                checked += 1
            print(f"[OK] Verified SeedSequence(2026) source hashes and split sizes for {checked}/192 entities.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify frozen score caches and inspect dataset provenance.")
    parser.add_argument("--verify-cache", action="store_true", help="Verify all 192 frozen .npz files and splits.")
    parser.add_argument("--list-sources", action="store_true", help="Print dataset sources, citations, and licenses.")
    args = parser.parse_args()

    if not args.verify_cache and not args.list_sources:
        parser.print_help()
        return
    if args.list_sources:
        list_sources()
    if args.verify_cache:
        verify_cache()


if __name__ == "__main__":
    main()
