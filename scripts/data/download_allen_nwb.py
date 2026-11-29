#!/usr/bin/env python3
"""Download the selected Allen natural-movie recordings and session metadata."""

import argparse
import shutil
from pathlib import Path

from prepare_brainsets import select_sessions

ROOT = Path(__file__).resolve().parents[2]
BRAINSET = "allen_visual_coding_neuropixels_movie_only"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/raw/allen"))
    parser.add_argument("--dataset-config", type=Path,
                        default=ROOT / "configs/dataset/allen_movie_only_32sessions.yaml")
    parser.add_argument("--sessions", nargs="+", help="Allen numeric session IDs (configured subset)")
    parser.add_argument("--dry-run", action="store_true", help="List IDs without network access")
    parser.add_argument("--min-free-gb", type=float, default=50)
    args = parser.parse_args()
    requested = [f"allen_{s}" for s in args.sessions] if args.sessions else None
    sessions = select_sessions(args.dataset_config, BRAINSET, requested)
    ids = [int(s.removeprefix("allen_")) for s in sessions]
    if args.dry_run:
        print("\n".join(map(str, ids)))
        return

    from allensdk.brain_observatory.ecephys.ecephys_project_cache import EcephysProjectCache

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    cache = EcephysProjectCache.from_warehouse(manifest=str(args.cache_dir / "manifest.json"))
    table = cache.get_session_table(suppress=[])
    missing = set(ids) - set(table.index)
    if missing:
        raise ValueError(f"Allen metadata is missing sessions: {sorted(missing)}")
    # AllenSDK has already cached the original sessions.csv. Keep it intact:
    # the public table renames genotype and can suppress acquisition metadata.
    for sid in ids:
        path = args.cache_dir / f"session_{sid}" / f"session_{sid}.nwb"
        if path.exists() and path.stat().st_size:
            print(f"Already downloaded: {sid}")
            continue
        if shutil.disk_usage(args.cache_dir).free / 1024**3 < args.min_free_gb:
            raise RuntimeError(f"Less than {args.min_free_gb:g} GiB free in {args.cache_dir}")
        print(f"Downloading session {sid}", flush=True)
        cache.get_session_data(sid)


if __name__ == "__main__":
    main()
