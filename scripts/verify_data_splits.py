#!/usr/bin/env python3
"""Audit Brainsets HDF5 files and frozen train/valid/test domains."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import yaml


SPLITS = ("train", "valid", "test")
REQUIRED_GROUPS = (
    "brainset",
    "session",
    "subject",
    "spikes",
    "units",
    "train_domain",
    "valid_domain",
    "test_domain",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-config",
        "--dataset_config",
        dest="dataset_config",
        type=Path,
        required=True,
    )
    parser.add_argument("--data-root", type=Path, default=Path("data/processed"))
    parser.add_argument("--expected-sessions", type=int)
    parser.add_argument("--obs-window", type=float, default=0.5)
    parser.add_argument("--pred-window", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--validate-temporaldata-load",
        action="store_true",
        help="Require temporaldata.Data.from_hdf5(..., lazy=True) to load each file.",
    )
    return parser.parse_args()


def load_selection(config_path: Path) -> list[tuple[str, str]]:
    payload = yaml.safe_load(config_path.read_text())
    if not isinstance(payload, list):
        raise ValueError("dataset config must be a list of selection blocks")
    selected: list[tuple[str, str]] = []
    for block in payload:
        for selection in block.get("selection", []):
            brainset = selection["brainset"]
            sessions = selection.get("sessions")
            if not sessions:
                raise ValueError(f"{brainset}: explicit sessions are required for a frozen audit")
            selected.extend((brainset, str(session)) for session in sessions)
    if not selected:
        raise ValueError("dataset config selected no sessions")
    if len(selected) != len(set(selected)):
        raise ValueError("dataset config contains duplicate sessions")
    return selected


def _decode(values: np.ndarray) -> list[str]:
    return [value.decode() if isinstance(value, bytes) else str(value) for value in values]


def _attr_text(group: h5py.Group, key: str) -> str:
    value = group.attrs.get(key, "")
    if isinstance(value, bytes):
        value = value.decode()
    return str(value)


def _intervals(handle: h5py.File, split: str) -> np.ndarray:
    group = handle[f"{split}_domain"]
    starts = np.asarray(group["start"], dtype=np.float64)
    ends = np.asarray(group["end"], dtype=np.float64)
    if starts.shape != ends.shape:
        raise ValueError(f"{split}_domain start/end shape mismatch")
    return np.column_stack([starts, ends])


def _assert_valid_intervals(intervals: np.ndarray, name: str) -> None:
    if intervals.ndim != 2 or intervals.shape[1] != 2 or not np.isfinite(intervals).all():
        raise ValueError(f"{name} intervals are malformed")
    if np.any(intervals[:, 0] >= intervals[:, 1]):
        raise ValueError(f"{name} contains non-positive intervals")
    order = np.argsort(intervals[:, 0])
    ordered = intervals[order]
    if len(ordered) > 1 and np.any(ordered[1:, 0] < ordered[:-1, 1]):
        raise ValueError(f"{name} contains overlapping intervals")


def _cross_overlap(a: np.ndarray, b: np.ndarray) -> bool:
    return any(max(x0, y0) < min(x1, y1) for x0, x1 in a for y0, y1 in b)


def _hash_intervals(split_intervals: dict[str, np.ndarray]) -> str:
    payload = {split: split_intervals[split].tolist() for split in SPLITS}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _interval_schema(handle: h5py.File) -> dict[str, Any]:
    interval_groups: list[str] = []
    missing_attribute: list[str] = []

    def visitor(name: str, obj: h5py.Group | h5py.Dataset) -> None:
        if not isinstance(obj, h5py.Group) or _attr_text(obj, "object") != "Interval":
            return
        interval_groups.append(name)
        if "allow_split_mask_overlap" not in obj.attrs:
            missing_attribute.append(name)

    handle.visititems(visitor)
    if missing_attribute:
        raise ValueError(
            "Interval groups missing allow_split_mask_overlap: "
            + ", ".join(sorted(missing_attribute))
        )
    return {
        "interval_group_count": len(interval_groups),
        "allow_split_mask_overlap_true_groups": sorted(
            name
            for name in interval_groups
            if bool(handle[name].attrs["allow_split_mask_overlap"])
        ),
    }


def audit_file(
    path: Path,
    brainset: str,
    session: str,
    validate_temporaldata_load: bool = False,
) -> dict[str, Any]:
    with h5py.File(path, "r") as handle:
        missing = [name for name in REQUIRED_GROUPS if name not in handle]
        if missing:
            raise ValueError(f"missing groups: {missing}")
        interval_schema = _interval_schema(handle)
        brainset_id = _attr_text(handle["brainset"], "id")
        session_id = _attr_text(handle["session"], "id")
        subject_id = _attr_text(handle["subject"], "id")
        task = _attr_text(handle["session"], "task")
        recording_date = _attr_text(handle["session"], "recording_date")
        if brainset_id != brainset or session_id != session:
            raise ValueError("HDF5 brainset/session identity does not match config")
        if not subject_id or not task or not recording_date:
            raise ValueError("subject/session task metadata is incomplete")
        if brainset == "perich_miller_population_2018" and (
            "trials" not in handle
            or any(key not in handle["trials"] for key in ("start", "end", "is_valid"))
        ):
            raise ValueError("trial metadata is incomplete")
        timestamps = np.asarray(handle["spikes/timestamps"], dtype=np.float64)
        unit_index = np.asarray(handle["spikes/unit_index"], dtype=np.int64)
        unit_ids = _decode(np.asarray(handle["units/id"]))
        if not len(unit_ids) or len(unit_ids) != len(set(unit_ids)):
            raise ValueError("unit IDs are empty or duplicated within the session")
        if timestamps.shape != unit_index.shape or not np.isfinite(timestamps).all():
            raise ValueError("spike timestamps/unit_index are malformed")
        if len(timestamps) > 1 and np.any(np.diff(timestamps) < 0):
            raise ValueError("spike timestamps are not monotonic")
        if len(unit_index) and (unit_index.min() < 0 or unit_index.max() >= len(unit_ids)):
            raise ValueError("spike unit_index is out of range")
        split_intervals = {split: _intervals(handle, split) for split in SPLITS}
        for split, intervals in split_intervals.items():
            _assert_valid_intervals(intervals, f"{split}_domain")
        for index, split_a in enumerate(SPLITS):
            for split_b in SPLITS[index + 1 :]:
                if _cross_overlap(split_intervals[split_a], split_intervals[split_b]):
                    raise ValueError(f"{split_a}/{split_b} domains overlap")
        mask_paths = {split: f"spikes/{split}_mask" for split in SPLITS}
        mask_presence = {split: path in handle for split, path in mask_paths.items()}
        if any(mask_presence.values()) and not all(mask_presence.values()):
            raise ValueError("spike split masks are only partially present")
        split_counts = None
        split_mask_status = "domain_only"
        if all(mask_presence.values()):
            split_counts = {}
            split_masks = []
            for split, mask_path in mask_paths.items():
                mask = np.asarray(handle[mask_path], dtype=bool)
                if mask.shape != timestamps.shape:
                    raise ValueError(f"{mask_path} shape mismatch")
                split_counts[split] = int(mask.sum())
                split_masks.append(mask)
            if np.any(np.vstack(split_masks).sum(axis=0) > 1):
                raise ValueError("spike split masks overlap")
            split_mask_status = "domains_and_masks"
        cursor_timestamps = None
        if "cursor/timestamps" in handle:
            cursor_timestamps = np.asarray(handle["cursor/timestamps"], dtype=np.float64)
            if not np.isfinite(cursor_timestamps).all() or np.any(np.diff(cursor_timestamps) < 0):
                raise ValueError("cursor timestamps are not finite and monotonic")
        temporaldata_load_passed = False
        if validate_temporaldata_load:
            from temporaldata import Data

            Data.from_hdf5(handle, lazy=True)
            temporaldata_load_passed = True
        return {
            "brainset": brainset,
            "session": session,
            "path": str(path.resolve()),
            "size_bytes": path.stat().st_size,
            "subject": subject_id,
            "task": task,
            "recording_date": recording_date,
            "n_units": len(unit_ids),
            "n_spikes": len(timestamps),
            "spike_time_start": float(timestamps[0]) if len(timestamps) else None,
            "spike_time_end": float(timestamps[-1]) if len(timestamps) else None,
            "n_cursor_samples": int(len(cursor_timestamps)) if cursor_timestamps is not None else None,
            "split_interval_counts": {
                split: int(len(value)) for split, value in split_intervals.items()
            },
            "split_mask_status": split_mask_status,
            "split_spike_counts": split_counts,
            "split_hash": _hash_intervals(split_intervals),
            "interval_schema": interval_schema,
            "temporaldata_load_passed": temporaldata_load_passed,
            "global_unit_ids": [
                f"{brainset}/{session}/{unit_id}" for unit_id in unit_ids
            ],
        }


def main() -> None:
    args = parse_args()
    selected = load_selection(args.dataset_config)
    if args.expected_sessions is not None and len(selected) != args.expected_sessions:
        raise ValueError(
            f"expected {args.expected_sessions} sessions, config selects {len(selected)}"
        )
    sessions = []
    failures = []
    global_unit_ids: list[str] = []
    for brainset, session in selected:
        path = args.data_root / brainset / f"{session}.h5"
        try:
            if not path.is_file():
                raise FileNotFoundError(path)
            result = audit_file(
                path,
                brainset,
                session,
                validate_temporaldata_load=args.validate_temporaldata_load,
            )
            global_unit_ids.extend(result.pop("global_unit_ids"))
            sessions.append(result)
        except Exception as exc:
            failures.append(
                {
                    "brainset": brainset,
                    "session": session,
                    "path": str(path),
                    "error": str(exc),
                }
            )
    if len(global_unit_ids) != len(set(global_unit_ids)):
        failures.append({"error": "globally prefixed unit IDs are not unique"})
    output = {
        "schema_version": 1,
        "dataset_config": str(args.dataset_config.resolve()),
        "data_root": str(args.data_root.resolve()),
        "expected_sessions": args.expected_sessions,
        "selected_sessions": len(selected),
        "validated_sessions": len(sessions),
        "obs_window_seconds": args.obs_window,
        "pred_window_seconds": args.pred_window,
        "seed": args.seed,
        "validate_temporaldata_load": args.validate_temporaldata_load,
        "all_passed": not failures and len(sessions) == len(selected),
        "sessions": sessions,
        "failures": failures,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(f"Validated {len(sessions)}/{len(selected)} sessions; report: {args.output}")
    if not output["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
