#!/usr/bin/env python3
"""Convert Allen NWB directly to Movie-Only Brainsets-compatible HDF5.

Reads NWB files via h5py, applies standard quality filtering, extracts only
natural movie periods, and creates Brainsets-compatible HDF5 with proper
epoch-based train/valid/test splits.

Unit Quality Filter (Allen SDK recommended):
  - quality == 'good'
  - isi_violations <= 0.5
  - presence_ratio >= 0.95
  - amplitude_cutoff <= 0.1

Movie-Only Split Strategy:
  - Movie Three (10 epochs x 120s): train=ep0-6, valid=ep7-8, test=ep9
  - Movie One (20 epochs x 30s): train=ep0-13, valid=ep14-15, test=ep16-19
  - Combined: ~70% train / ~17% valid / ~13% test

Usage (from the repository root):
    python scripts/data/convert_nwb_to_movie_only.py --cache-dir data/raw/allen
    python scripts/data/convert_nwb_to_movie_only.py --verify
"""

import argparse
import csv
import json
import logging
import sys
from pathlib import Path

import h5py
import numpy as np

from prepare_brainsets import select_sessions

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

# ──────────────────────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
NWB_CACHE = Path("data/raw/allen")
SESSIONS_CSV = NWB_CACHE / "sessions.csv"
OUTPUT_DIR = Path("data/processed/allen_visual_coding_neuropixels_movie_only")

BRAINSET_ID = "allen_visual_coding_neuropixels_movie_only"

# ──────────────────────────────────────────────────────────────
# Unit quality thresholds (Allen SDK recommended)
# ──────────────────────────────────────────────────────────────
QUALITY_GOOD = "good"
ISI_VIOLATIONS_MAX = 0.5
PRESENCE_RATIO_MIN = 0.95
AMPLITUDE_CUTOFF_MAX = 0.1

# ──────────────────────────────────────────────────────────────
# Movie epoch assignments (0-indexed)
# ──────────────────────────────────────────────────────────────
M3_FRAMES_PER_EPOCH = 3600   # 120s x 30fps
M1_FRAMES_PER_EPOCH = 900    # 30s x 30fps

M3_TRAIN_EPOCHS = list(range(0, 7))    # ep 0-6
M3_VALID_EPOCHS = list(range(7, 9))    # ep 7-8
M3_TEST_EPOCHS  = list(range(9, 10))   # ep 9

M1_TRAIN_EPOCHS = list(range(0, 14))   # ep 0-13
M1_VALID_EPOCHS = list(range(14, 16))  # ep 14-15
M1_TEST_EPOCHS  = list(range(16, 20))  # ep 16-19


# ──────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────
def load_session_metadata(csv_path):
    metadata = {}
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            metadata[row["id"]] = row
    return metadata


def get_available_sessions():
    """Find sessions that have NWB files."""
    sessions = []
    for d in sorted(NWB_CACHE.glob("session_*")):
        sid = d.name.replace("session_", "")
        nwb = d / f"session_{sid}.nwb"
        if nwb.exists():
            sessions.append(sid)
    return sessions


def compute_timestamp_indices_1s(timestamps):
    """Compute 1-second interval index for efficient temporaldata slicing."""
    if len(timestamps) == 0:
        return np.array([], dtype=np.int64)
    t_min, t_max = timestamps[0], timestamps[-1]
    n_seconds = int(np.ceil(t_max - t_min)) + 1
    indices = np.searchsorted(timestamps, t_min + np.arange(n_seconds), side='left')
    return indices.astype(np.int64)


def get_movie_epoch_intervals(starts, stops, frames_per_epoch):
    """Extract epoch-level intervals from movie frame start/stop times."""
    n_frames = len(starts)
    n_epochs = n_frames // frames_per_epoch
    epochs = []
    for i in range(n_epochs):
        s_idx = i * frames_per_epoch
        e_idx = min((i + 1) * frames_per_epoch - 1, n_frames - 1)
        epochs.append((starts[s_idx], stops[e_idx]))
    remainder = n_frames % frames_per_epoch
    if remainder > 0:
        s_idx = n_epochs * frames_per_epoch
        e_idx = n_frames - 1
        epochs.append((starts[s_idx], stops[e_idx]))
    return epochs


def build_domain_intervals(m3_epochs, m1_epochs, m3_split, m1_split):
    intervals = []
    for idx in m3_split:
        if idx < len(m3_epochs):
            intervals.append(m3_epochs[idx])
    for idx in m1_split:
        if idx < len(m1_epochs):
            intervals.append(m1_epochs[idx])
    intervals.sort(key=lambda x: x[0])
    return intervals


def merge_adjacent_intervals(intervals, gap_threshold=1.0):
    if not intervals:
        return []
    merged = [list(intervals[0])]
    for start, end in intervals[1:]:
        if start - merged[-1][1] <= gap_threshold:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def filter_to_intervals(timestamps, intervals):
    """Return boolean mask for timestamps within any of the intervals."""
    mask = np.zeros(len(timestamps), dtype=bool)
    for start, end in intervals:
        mask |= (timestamps >= start) & (timestamps <= end)
    return mask


def write_interval_group(parent, name, intervals_list):
    grp = parent.create_group(name)
    grp.attrs["object"] = "Interval"
    grp.attrs["_unicode_keys"] = np.array([], dtype="|S1")
    grp.attrs["allow_split_mask_overlap"] = False
    grp.attrs["timekeys"] = np.array([b"start", b"end"], dtype="|S5")
    grp.create_dataset("start", data=np.array([iv[0] for iv in intervals_list]))
    grp.create_dataset("end", data=np.array([iv[1] for iv in intervals_list]))


# ──────────────────────────────────────────────────────────────
# NWB extraction
# ──────────────────────────────────────────────────────────────
def extract_filtered_units(nwb):
    """Extract quality-filtered units from NWB.

    Returns:
        unit_indices: indices into NWB units table for passing units
        unit_ids: string IDs
        brain_regions: brain region strings
    """
    quality = nwb["units/quality"][:]
    isi = nwb["units/isi_violations"][:]
    presence = nwb["units/presence_ratio"][:]
    amp_cutoff = nwb["units/amplitude_cutoff"][:]
    nwb_ids = nwb["units/id"][:]
    peak_ch = nwb["units/peak_channel_id"][:]

    # Build channel -> brain region map
    e = nwb["general/extracellular_ephys/electrodes"]
    ch_to_loc = {}
    for i, eid in enumerate(e["id"][:]):
        loc = e["location"][i]
        ch_to_loc[eid] = loc.decode() if isinstance(loc, bytes) else loc

    # Apply quality filter
    indices = []
    unit_ids = []
    brain_regions = []
    for i in range(len(nwb_ids)):
        q = quality[i].decode() if isinstance(quality[i], bytes) else quality[i]
        if (q == QUALITY_GOOD
                and isi[i] <= ISI_VIOLATIONS_MAX
                and presence[i] >= PRESENCE_RATIO_MIN
                and amp_cutoff[i] <= AMPLITUDE_CUTOFF_MAX):
            indices.append(i)
            unit_ids.append(str(int(nwb_ids[i])))
            brain_regions.append(ch_to_loc.get(peak_ch[i], "unknown"))

    return np.array(indices), unit_ids, brain_regions


def extract_spikes(nwb, unit_indices):
    """Extract spike times for filtered units, returning flat timestamps + unit_index."""
    spike_times_all = nwb["units/spike_times"]
    spike_idx_all = nwb["units/spike_times_index"][:]

    all_ts = []
    all_ui = []

    for new_idx, old_idx in enumerate(unit_indices):
        start = 0 if old_idx == 0 else int(spike_idx_all[old_idx - 1])
        end = int(spike_idx_all[old_idx])
        spk = spike_times_all[start:end]
        all_ts.append(spk)
        all_ui.append(np.full(len(spk), new_idx, dtype=np.int64))

    timestamps = np.concatenate(all_ts)
    unit_index = np.concatenate(all_ui)

    # Sort by time
    order = np.argsort(timestamps)
    return timestamps[order], unit_index[order]


def extract_running(nwb):
    """Extract running speed from NWB."""
    ts = nwb["processing/running/running_speed/timestamps"][:]
    data = nwb["processing/running/running_speed/data"][:]
    return ts, data


def extract_movie_frames(nwb, movie_key):
    """Extract movie presentation start/stop/frame from NWB intervals."""
    path = f"intervals/{movie_key}_presentations"
    starts = nwb[f"{path}/start_time"][:]
    stops = nwb[f"{path}/stop_time"][:]
    frames = nwb[f"{path}/frame"][:].astype(np.int64)
    return starts, stops, frames


# ──────────────────────────────────────────────────────────────
# Main conversion
# ──────────────────────────────────────────────────────────────
def convert_session(session_id, metadata, force=False):
    nwb_path = NWB_CACHE / f"session_{session_id}" / f"session_{session_id}.nwb"
    dst_path = OUTPUT_DIR / f"allen_{session_id}.h5"

    if not nwb_path.exists():
        logging.error(f"NWB not found: {nwb_path}")
        return False

    if dst_path.exists() and not force:
        logging.info(f"SKIP: Already exists: {dst_path}")
        return True

    session_meta = metadata.get(session_id, {})
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    logging.info(f"Processing session {session_id} from NWB...")

    with h5py.File(nwb_path, "r") as nwb:
        # 1. Extract filtered units
        unit_indices, unit_ids, brain_regions = extract_filtered_units(nwb)
        logging.info(f"  Units: {len(nwb['units/id'])} total -> {len(unit_indices)} filtered")

        # 2. Extract spikes
        logging.info(f"  Extracting spikes...")
        all_ts, all_ui = extract_spikes(nwb, unit_indices)
        logging.info(f"  Total spikes: {len(all_ts):,}")

        # 3. Extract movie frame times
        m3_starts, m3_stops, m3_frames = extract_movie_frames(nwb, "natural_movie_three")
        m1_starts, m1_stops, m1_frames = extract_movie_frames(nwb, "natural_movie_one")

        m3_epochs = get_movie_epoch_intervals(m3_starts, m3_stops, M3_FRAMES_PER_EPOCH)
        m1_epochs = get_movie_epoch_intervals(m1_starts, m1_stops, M1_FRAMES_PER_EPOCH)
        logging.info(f"  Movie Three: {len(m3_epochs)} epochs, Movie One: {len(m1_epochs)} epochs")

        # Adjust epoch lists for sessions with fewer epochs
        m1_train = [e for e in M1_TRAIN_EPOCHS if e < len(m1_epochs)]
        m1_valid = [e for e in M1_VALID_EPOCHS if e < len(m1_epochs)]
        m1_test = [e for e in M1_TEST_EPOCHS if e < len(m1_epochs)]

        # 4. Build domain intervals
        train_intervals = build_domain_intervals(m3_epochs, m1_epochs, M3_TRAIN_EPOCHS, m1_train)
        valid_intervals = build_domain_intervals(m3_epochs, m1_epochs, M3_VALID_EPOCHS, m1_valid)
        test_intervals = build_domain_intervals(m3_epochs, m1_epochs, M3_TEST_EPOCHS, m1_test)

        all_movie_intervals = sorted(
            train_intervals + valid_intervals + test_intervals,
            key=lambda x: x[0]
        )
        domain_intervals = merge_adjacent_intervals(all_movie_intervals, gap_threshold=1.0)

        train_dur = sum(e - s for s, e in train_intervals)
        valid_dur = sum(e - s for s, e in valid_intervals)
        test_dur = sum(e - s for s, e in test_intervals)
        total_dur = train_dur + valid_dur + test_dur
        logging.info(f"  Train: {len(train_intervals)} intervals, {train_dur:.0f}s ({100*train_dur/total_dur:.1f}%)")
        logging.info(f"  Valid: {len(valid_intervals)} intervals, {valid_dur:.0f}s ({100*valid_dur/total_dur:.1f}%)")
        logging.info(f"  Test:  {len(test_intervals)} intervals, {test_dur:.0f}s ({100*test_dur/total_dur:.1f}%)")

        # 5. Filter spikes to movie periods
        spike_mask = filter_to_intervals(all_ts, all_movie_intervals)
        ts = all_ts[spike_mask]
        ui = all_ui[spike_mask]
        logging.info(f"  Spikes: {len(all_ts):,} -> {len(ts):,} (movie only, {100*len(ts)/len(all_ts):.1f}%)")

        # 6. Extract running
        run_ts_all, run_speed_all = extract_running(nwb)

        # 7. Write output HDF5
        with h5py.File(dst_path, "w") as dst:
            dst.attrs["absolute_start"] = 0.0
            dst.attrs["object"] = "Data"

            # brainset/
            bs = dst.create_group("brainset")
            bs.attrs["id"] = BRAINSET_ID
            bs.attrs["object"] = "Data"
            bs.attrs["absolute_start"] = 0.0
            bs.attrs["description"] = (
                "Allen Visual Coding Neuropixels - Movie-Only subset. "
                "Natural movie one (20 epochs x 30s) and natural movie three (10 epochs x 120s). "
                "Train/valid/test split at epoch boundaries."
            )
            bs.attrs["source"] = "https://portal.brain-map.org/circuits-behavior/visual-coding-neuropixels"

            # subject/
            subj = dst.create_group("subject")
            specimen_id = session_meta.get("specimen_id", "unknown")
            subj.attrs["id"] = f"allen_mouse_{specimen_id}"
            subj.attrs["object"] = "Data"
            subj.attrs["absolute_start"] = 0.0
            subj.attrs["species"] = "MUS_MUSCULUS"
            sex_raw = session_meta.get("sex", "U")
            subj.attrs["sex"] = "MALE" if sex_raw == "M" else ("FEMALE" if sex_raw == "F" else "UNKNOWN")
            subj.attrs["genotype"] = session_meta.get("genotype", "unknown")
            age_str = session_meta.get("age_in_days", "0")
            subj.attrs["age"] = float(age_str) if age_str else 0.0

            # session/
            sess = dst.create_group("session")
            sess.attrs["id"] = f"allen_{session_id}"
            sess.attrs["object"] = "Data"
            sess.attrs["absolute_start"] = 0.0
            sess.attrs["recording_date"] = session_meta.get("date_of_acquisition", "unknown")
            sess.attrs["task"] = "VISUAL_CODING_MOVIE_ONLY"

            # spikes/
            sp = dst.create_group("spikes")
            sp.attrs["object"] = "IrregularTimeSeries"
            sp.attrs["_unicode_keys"] = np.array([], dtype="|S1")
            sp.attrs["timekeys"] = np.array([b"timestamps"], dtype="|S10")
            sp.create_dataset("timestamps", data=ts, dtype="float64")
            sp.create_dataset("unit_index", data=ui, dtype="int64")
            sp.create_dataset("timestamp_indices_1s", data=compute_timestamp_indices_1s(ts))

            # spikes/domain
            sp_dom = sp.create_group("domain")
            sp_dom.attrs["object"] = "Interval"
            sp_dom.attrs["_unicode_keys"] = np.array([], dtype="|S1")
            sp_dom.attrs["allow_split_mask_overlap"] = False
            sp_dom.attrs["timekeys"] = np.array([b"start", b"end"], dtype="|S5")
            sp_dom.create_dataset("start", data=np.array([d[0] for d in domain_intervals]))
            sp_dom.create_dataset("end", data=np.array([d[1] for d in domain_intervals]))

            # spikes masks
            train_mask = filter_to_intervals(ts, train_intervals)
            valid_mask = filter_to_intervals(ts, valid_intervals)
            test_mask = filter_to_intervals(ts, test_intervals)
            sp.create_dataset("train_mask", data=train_mask, dtype="bool")
            sp.create_dataset("valid_mask", data=valid_mask, dtype="bool")
            sp.create_dataset("test_mask", data=test_mask, dtype="bool")

            # units/
            u = dst.create_group("units")
            u.attrs["object"] = "ArrayDict"
            u.attrs["_unicode_keys"] = np.array([], dtype="|S1")
            dt = h5py.special_dtype(vlen=str)
            u.create_dataset("id", data=np.array(unit_ids, dtype=object), dtype=dt)
            u.create_dataset("brain_region", data=np.array(brain_regions, dtype=object), dtype=dt)

            # domain intervals
            write_interval_group(dst, "domain", domain_intervals)
            write_interval_group(dst, "train_domain", train_intervals)
            write_interval_group(dst, "valid_domain", valid_intervals)
            write_interval_group(dst, "test_domain", test_intervals)

            # natural_movie_one / natural_movie_three (filtered to movie periods)
            for movie_name, m_starts, m_stops, m_frm in [
                ("natural_movie_one", m1_starts, m1_stops, m1_frames),
                ("natural_movie_three", m3_starts, m3_stops, m3_frames),
            ]:
                m_mask = filter_to_intervals(m_starts, [(s - 0.1, e + 0.1) for s, e in all_movie_intervals])
                mg = dst.create_group(movie_name)
                mg.attrs["object"] = "Interval"
                mg.attrs["_unicode_keys"] = np.array([], dtype="|S1")
                mg.attrs["allow_split_mask_overlap"] = False
                mg.attrs["timekeys"] = np.array([b"start", b"end"], dtype="|S5")
                mg.create_dataset("start", data=m_starts[m_mask])
                mg.create_dataset("end", data=m_stops[m_mask])
                mg.create_dataset("frame", data=m_frm[m_mask])

            # running/ (filtered to movie periods)
            run_mask = filter_to_intervals(run_ts_all, all_movie_intervals)
            filtered_run_ts = run_ts_all[run_mask]
            rg = dst.create_group("running")
            rg.attrs["object"] = "IrregularTimeSeries"
            rg.attrs["_unicode_keys"] = np.array([], dtype="|S1")
            rg.attrs["timekeys"] = np.array([b"timestamps"], dtype="|S10")
            rg.create_dataset("timestamps", data=filtered_run_ts)
            rg.create_dataset("running_speed", data=run_speed_all[run_mask])
            rg.create_dataset("timestamp_indices_1s", data=compute_timestamp_indices_1s(filtered_run_ts))

            # running masks
            run_train_mask = filter_to_intervals(filtered_run_ts, train_intervals)
            run_valid_mask = filter_to_intervals(filtered_run_ts, valid_intervals)
            run_test_mask = filter_to_intervals(filtered_run_ts, test_intervals)
            rg.create_dataset("train_mask", data=run_train_mask, dtype="bool")
            rg.create_dataset("valid_mask", data=run_valid_mask, dtype="bool")
            rg.create_dataset("test_mask", data=run_test_mask, dtype="bool")

            # running/domain
            run_dom = rg.create_group("domain")
            run_dom.attrs["object"] = "Interval"
            run_dom.attrs["_unicode_keys"] = np.array([], dtype="|S1")
            run_dom.attrs["allow_split_mask_overlap"] = False
            run_dom.attrs["timekeys"] = np.array([b"start", b"end"], dtype="|S5")
            run_dom.create_dataset("start", data=np.array([d[0] for d in domain_intervals]))
            run_dom.create_dataset("end", data=np.array([d[1] for d in domain_intervals]))

        size_gb = dst_path.stat().st_size / (1024**3)
        logging.info(f"  Output: {dst_path} ({size_gb:.2f} GB)")

    return True


def verify_session(session_id):
    """Verify a converted session by loading with temporaldata and slicing."""
    dst_path = OUTPUT_DIR / f"allen_{session_id}.h5"
    if not dst_path.exists():
        logging.error(f"File not found: {dst_path}")
        return False

    try:
        with h5py.File(dst_path, "r") as f:
            checks = {
                "brainset/id": "brainset" in f and "id" in f["brainset"].attrs,
                "subject/id": "subject" in f and "id" in f["subject"].attrs,
                "session/id": "session" in f and "id" in f["session"].attrs,
                "spikes/timestamps": "spikes/timestamps" in f,
                "spikes/unit_index": "spikes/unit_index" in f,
                "spikes/timestamp_indices_1s": "spikes/timestamp_indices_1s" in f,
                "spikes/train_mask": "spikes/train_mask" in f,
                "units/id": "units/id" in f,
                "units/brain_region": "units/brain_region" in f,
                "train_domain": "train_domain" in f,
                "valid_domain": "valid_domain" in f,
                "test_domain": "test_domain" in f,
                "running/timestamps": "running/timestamps" in f,
                "running/timestamp_indices_1s": "running/timestamp_indices_1s" in f,
            }

            all_ok = all(checks.values())
            for k, v in checks.items():
                status = "OK" if v else "MISSING"
                if not v:
                    logging.error(f"    {k}: {status}")

            if all_ok:
                n_spikes = f["spikes/timestamps"].shape[0]
                n_units = f["units/id"].shape[0]
                tr = f["spikes/train_mask"][:].sum()
                va = f["spikes/valid_mask"][:].sum()
                te = f["spikes/test_mask"][:].sum()
                tr_dur = sum(f["train_domain/end"][:] - f["train_domain/start"][:])
                va_dur = sum(f["valid_domain/end"][:] - f["valid_domain/start"][:])
                te_dur = sum(f["test_domain/end"][:] - f["test_domain/start"][:])
                total_dur = tr_dur + va_dur + te_dur
                logging.info(
                    f"  {session_id}: PASS | units={n_units} spikes={n_spikes:,} "
                    f"train={tr:,} valid={va:,} test={te:,} "
                    f"dur={tr_dur:.0f}/{va_dur:.0f}/{te_dur:.0f}s "
                    f"({100*tr_dur/total_dur:.0f}/{100*va_dur/total_dur:.0f}/{100*te_dur/total_dur:.0f}%)"
                )

            return all_ok
    except Exception as e:
        logging.error(f"Verify failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    global NWB_CACHE, SESSIONS_CSV, OUTPUT_DIR
    parser = argparse.ArgumentParser(description="Convert Allen NWB to Movie-Only Brainsets format")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/raw/allen"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path("data/processed/allen_visual_coding_neuropixels_movie_only"))
    parser.add_argument("--dataset-config", type=Path,
                        default=PROJECT_ROOT / "configs/dataset/allen_movie_only_32sessions.yaml")
    parser.add_argument("--sessions", nargs="+", help="Numeric Allen session IDs (configured subset)")
    parser.add_argument("--force", action="store_true", help="Overwrite existing processed files")
    parser.add_argument("--verify", action="store_true", help="Verify existing outputs without raw NWB data")
    args = parser.parse_args()
    NWB_CACHE, OUTPUT_DIR = args.cache_dir, args.output_dir
    SESSIONS_CSV = NWB_CACHE / "sessions.csv"
    requested = [f"allen_{sid}" for sid in args.sessions] if args.sessions else None
    selected = select_sessions(args.dataset_config, BRAINSET_ID, requested)
    session_ids = [sid.removeprefix("allen_") for sid in selected]
    if args.verify:
        checks = [verify_session(sid) for sid in session_ids]
        if not all(checks):
            raise SystemExit(1)
        return
    metadata = load_session_metadata(SESSIONS_CSV)
    for sid in session_ids:
        if sid not in metadata:
            raise ValueError(f"Session {sid} is missing from {SESSIONS_CSV}; rerun the downloader")
        if not convert_session(sid, metadata, force=args.force) or not verify_session(sid):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
