#!/usr/bin/env python3
"""Download and preprocess the selected PM or ODS sessions with frozen pipelines."""

import argparse
import importlib
import importlib.util
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DATASETS = {
    "pm": ("perich_miller_population_2018", "perich_miller_10sessions.yaml"),
    "ods": ("odoherty_sabes_nonhuman_2017", "odoherty_sabes_47sessions.yaml"),
}


def select_sessions(config_path, brainset, requested=None):
    entries = yaml.safe_load(Path(config_path).read_text())
    sessions = [str(s) for block in entries for selection in block["selection"]
                if selection["brainset"] == brainset for s in selection["sessions"]]
    if not sessions or len(sessions) != len(set(sessions)):
        raise ValueError("The dataset config must select unique explicit sessions")
    if requested is not None:
        unknown = set(requested) - set(sessions)
        if unknown:
            raise ValueError(f"Sessions outside the configured dataset: {sorted(unknown)}")
        sessions = [s for s in sessions if s in requested]
    return sessions


def load_pipeline(dataset):
    if dataset == "ods":
        return importlib.import_module(
            "brainsets_pipelines.odoherty_sabes_nonhuman_2017.pipeline"
        ).Pipeline
    path = Path(__file__).parent / "pipelines/perich_miller_population_2018/pipeline.py"
    spec = importlib.util.spec_from_file_location("neurohorizon_pm_pipeline", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Pipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--dataset-config", type=Path)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--sessions", nargs="+")
    parser.add_argument("--dry-run", action="store_true", help="List selected sessions without network access")
    parser.add_argument("--redownload", action="store_true")
    parser.add_argument("--reprocess", action="store_true")
    args = parser.parse_args()
    brainset, config_name = DATASETS[args.dataset]
    config_path = args.dataset_config or ROOT / "configs/dataset" / config_name
    sessions = select_sessions(config_path, brainset, args.sessions)
    if args.dry_run:
        print("\n".join(sessions))
        return
    pipeline_cls = load_pipeline(args.dataset)
    raw_dir, processed_dir = args.raw_dir / brainset, args.processed_dir / brainset
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    flags = (["--redownload"] if args.redownload else []) + (["--reprocess"] if args.reprocess else [])
    pipeline_args = pipeline_cls.parser.parse_args(flags)
    manifest = pipeline_cls.get_manifest(raw_dir, pipeline_args)
    missing = set(sessions) - set(manifest.index)
    if missing:
        raise ValueError(f"Upstream manifest is missing configured sessions: {sorted(missing)}")
    pipeline = pipeline_cls(raw_dir=raw_dir, processed_dir=processed_dir, args=pipeline_args)
    for session in sessions:
        if (processed_dir / f"{session}.h5").exists() and not args.reprocess:
            print(f"Already processed: {session}")
            continue
        item = manifest.loc[session].copy()
        item.Index = session
        pipeline._asset_id = session
        # Propagate download/conversion failures to a nonzero command exit.
        path = pipeline.download(item)
        pipeline.process(path)


if __name__ == "__main__":
    main()
