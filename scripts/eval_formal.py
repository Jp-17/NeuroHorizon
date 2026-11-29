#!/usr/bin/env python3
"""Evaluate NeuroHorizon checkpoints in teacher-forced or rollout mode.

Use --skip-trial for continuous datasets (ODS and Allen). Use --data-root-override
when moving a checkpoint to another machine. Full Lightning checkpoints must
come from a trusted source.
"""

import argparse
import json
import math
from itertools import islice
import numpy as np
import logging
import re
import sys
from collections import defaultdict
from pathlib import Path

CURRENT_REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = CURRENT_REPO_ROOT / "src"

for import_root in (str(SRC_ROOT), str(CURRENT_REPO_ROOT)):
    if import_root not in sys.path:
        sys.path.insert(0, import_root)

import hydra
import torch
from omegaconf import OmegaConf, DictConfig
from torch.utils.data import DataLoader

from torch_brain.data import Dataset, collate
from torch_brain.data.sampler import SequentialFixedWindowSampler
from torch_brain.data.trial_sampler import TrialAlignedSampler
from torch_brain.models import NeuroHorizon
from torch_brain.transforms import Compose
from torch_brain.utils.neurohorizon_metrics import (
    fp_bps_per_bin_stats,
    fp_bps_stats,
    fp_bps_stats_per_sample,
    finalize_fp_bps_from_stats,
    finalize_fp_bps_per_bin_from_stats,
    finalize_ibl_mtm_bps_from_stats,
    finalize_r2_from_stats,
    ibl_mtm_bps_batch_stats,
    psth_r2,
    r2_stats,
    compute_null_rates,
    build_null_rate_lookup,
)

logger = logging.getLogger(__name__)


def _per_bin_metadata(model, n_bins: int) -> dict:
    nominal_bin_size_ms = int(round(model.bin_size * 1000))
    pred_window_ms = int(round(model.pred_window * 1000))

    if (
        hasattr(model, "pred_bin_edges_s")
        and hasattr(model, "pred_bin_centers_s")
        and len(model.pred_bin_edges_s) == n_bins + 1
        and len(model.pred_bin_centers_s) == n_bins
    ):
        starts_ms = [round(float(x) * 1000, 3) for x in model.pred_bin_edges_s[:-1]]
        ends_ms = [round(float(x) * 1000, 3) for x in model.pred_bin_edges_s[1:]]
        centers_ms = [round(float(x) * 1000, 3) for x in model.pred_bin_centers_s]
        widths_ms = [round(end - start, 3) for start, end in zip(starts_ms, ends_ms)]
        policy = "native_model_grid" if getattr(model, "has_nonuniform_pred_bins", False) else "uniform_model_grid"
        return {
            "per_bin_policy": policy,
            "per_bin_bin_size_ms": nominal_bin_size_ms,
            "per_bin_full_bin_count": n_bins,
            "per_bin_covered_window_ms": pred_window_ms,
            "per_bin_excluded_tail_ms": 0,
            "per_bin_bin_starts_ms": starts_ms,
            "per_bin_bin_ends_ms": ends_ms,
            "per_bin_bin_centers_ms": centers_ms,
            "per_bin_bin_widths_ms": widths_ms,
        }

    covered_window_ms = int(round(n_bins * model.bin_size * 1000))
    excluded_tail_ms = int(round(max(pred_window_ms - covered_window_ms, 0)))
    return {
        "per_bin_policy": "full_bins_only" if excluded_tail_ms > 0 else "full_window",
        "per_bin_bin_size_ms": nominal_bin_size_ms,
        "per_bin_full_bin_count": n_bins,
        "per_bin_covered_window_ms": covered_window_ms,
        "per_bin_excluded_tail_ms": excluded_tail_ms,
        "per_bin_bin_starts_ms": [round(i * nominal_bin_size_ms, 3) for i in range(n_bins)],
        "per_bin_bin_ends_ms": [round((i + 1) * nominal_bin_size_ms, 3) for i in range(n_bins)],
        "per_bin_bin_centers_ms": [round((i + 0.5) * nominal_bin_size_ms, 3) for i in range(n_bins)],
        "per_bin_bin_widths_ms": [round(float(nominal_bin_size_ms), 3)] * n_bins,
    }


def _training_bin_widths(model):
    """Compute effective bin widths used by the floor+clip training target.

    For windows not evenly divisible by bin_size, the last bin absorbs the
    remainder (e.g. 250ms / 20ms -> bins 0-10 are 20ms, bin 11 is 30ms).
    Returns widths in seconds as a numpy array of shape [T_pred_bins].
    """
    import numpy as np
    T = model.T_pred_bins
    widths = np.full(T, model.bin_size, dtype=np.float64)
    total_uniform = T * model.bin_size
    if total_uniform < model.pred_window - 1e-9:
        widths[-1] += model.pred_window - total_uniform
    return widths


def _per_bin_null_adjustment(model, device):
    """Compute per-bin additive null log-rate correction for non-uniform bins.

    Returns None if all bins are uniform (no adjustment needed), otherwise
    a [T] tensor where each entry is log(actual_width / nominal_bin_size).
    """
    import numpy as np
    widths = _training_bin_widths(model)
    if np.allclose(widths, model.bin_size, atol=1e-9):
        return None
    adj = np.log(widths / model.bin_size)
    return torch.tensor(adj, device=device, dtype=torch.float32)


def _training_bin_metadata(model) -> dict:
    """Build per-bin metadata reflecting the floor+clip training grid."""
    import numpy as np
    T = model.T_pred_bins
    widths = _training_bin_widths(model)
    starts = np.zeros(T, dtype=np.float64)
    for i in range(1, T):
        starts[i] = starts[i - 1] + widths[i - 1]
    ends = starts + widths
    centers = (starts + ends) / 2
    pred_window_ms = int(round(model.pred_window * 1000))
    nominal_bin_size_ms = int(round(model.bin_size * 1000))
    return {
        "per_bin_policy": "training_grid_floor_clip",
        "per_bin_bin_size_ms": nominal_bin_size_ms,
        "per_bin_full_bin_count": T,
        "per_bin_covered_window_ms": pred_window_ms,
        "per_bin_excluded_tail_ms": 0,
        "per_bin_bin_starts_ms": [round(s * 1000, 3) for s in starts],
        "per_bin_bin_ends_ms": [round(e * 1000, 3) for e in ends],
        "per_bin_bin_centers_ms": [round(c * 1000, 3) for c in centers],
        "per_bin_bin_widths_ms": [round(w * 1000, 3) for w in widths],
    }


def _ensure_unit_buffer_size(
    buffer: torch.Tensor | None,
    size: int,
    device: torch.device,
) -> torch.Tensor:
    """Grow a per-unit accumulation buffer to at least ``size``."""
    if buffer is None:
        return torch.zeros(size, device=device, dtype=torch.float64)
    if buffer.shape[0] >= size:
        return buffer
    grown = torch.zeros(size, device=device, dtype=torch.float64)
    grown[: buffer.shape[0]] = buffer
    return grown


def _version_key(path: Path) -> int:
    match = re.search(r"version_(\d+)", str(path))
    return int(match.group(1)) if match else -1


def _iter_checkpoint_dirs(log_path: Path) -> list[Path]:
    version_dirs = sorted(log_path.glob("lightning_logs/version_*"), key=_version_key)
    checkpoint_dirs = [version_dir / "checkpoints" for version_dir in version_dirs]
    if checkpoint_dirs:
        return [path for path in checkpoint_dirs if path.exists()]

    direct_dir = log_path / "checkpoints"
    if direct_dir.exists():
        return [direct_dir]

    return sorted(log_path.glob("**/checkpoints"))


def _load_checkpoint_summary(checkpoint_dir: Path) -> dict | None:
    summary_path = checkpoint_dir / "checkpoint_summary.json"
    if not summary_path.exists():
        return None
    return json.loads(summary_path.read_text())


def find_checkpoint(log_dir: str, checkpoint_kind: str = "best") -> str:
    """Find the requested checkpoint inside a Lightning log directory."""
    log_path = Path(log_dir)
    checkpoint_dirs = _iter_checkpoint_dirs(log_path)
    if not checkpoint_dirs:
        raise FileNotFoundError(f"No checkpoints/ directory found in {log_dir}")

    for checkpoint_dir in reversed(checkpoint_dirs):
        summary = _load_checkpoint_summary(checkpoint_dir)
        if checkpoint_kind == "best":
            summary_path = summary.get("best_alias_path") if summary else None
            if summary_path and (checkpoint_dir / Path(summary_path).name).exists():
                return str(checkpoint_dir / Path(summary_path).name)

            best_alias = checkpoint_dir / "best.ckpt"
            if best_alias.exists():
                return str(best_alias)

            monitored = sorted(
                [path for path in checkpoint_dir.glob("*.ckpt") if path.name != "last.ckpt"],
                key=lambda path: path.stat().st_mtime,
            )
            if monitored:
                return str(monitored[-1])
        else:
            summary_path = summary.get("last_alias_path") if summary else None
            if summary_path and (checkpoint_dir / Path(summary_path).name).exists():
                return str(checkpoint_dir / Path(summary_path).name)

            last_ckpt = checkpoint_dir / "last.ckpt"
            if last_ckpt.exists():
                return str(last_ckpt)

    raise FileNotFoundError(f"No {checkpoint_kind} checkpoint found in {log_dir}")


def load_model_from_checkpoint(
    ckpt_path: str,
    device: torch.device,
    dataset_override: str | None = None,
    data_root_override: str | None = None,
):
    """Load model and config from a checkpoint."""
    logger.info(f"Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = OmegaConf.create(ckpt["hyper_parameters"])

    if data_root_override:
        logger.info(f"Overriding data_root with: {data_root_override}")
        cfg.data_root = data_root_override

    if dataset_override:
        import yaml
        logger.info(f"Overriding dataset config with: {dataset_override}")
        with open(dataset_override) as _f:
            cfg.dataset = yaml.safe_load(_f)

    # Strip parameters not accepted by current model class
    import inspect as _insp
    _target_cls = hydra.utils.get_class(cfg.model['_target_'])
    _valid_params = set(_insp.signature(_target_cls.__init__).parameters.keys())
    _cfg_keys = [k for k in cfg.model if not k.startswith('_')]
    for _k in _cfg_keys:
        if _k not in _valid_params:
            logger.warning(f'Stripping checkpoint config key not in model signature: {_k}')
            del cfg.model[_k]
    model = hydra.utils.instantiate(cfg.model)

    # Load weights
    state_dict = {
        k.replace("model.", ""): v
        for k, v in ckpt["state_dict"].items()
        if k.startswith("model.")
    }

    if dataset_override:
        # Fine-tuned transfer checkpoints may inherit the pretraining dataset
        # in hyper_parameters while their state_dict contains an extended target
        # vocabulary. Let the checkpoint restore its saved vocab, then compute
        # null rates from the overridden target training split.
        model.load_state_dict(state_dict)
        train_dataset = Dataset(
            root=cfg.data_root,
            config=cfg.dataset,
            split="train",
        )
        train_dataset.disable_data_leakage_check()
    else:
        # Standard checkpoints are initialized from their own training dataset.
        train_dataset = Dataset(
            root=cfg.data_root,
            config=cfg.dataset,
            split="train",
        )
        train_dataset.disable_data_leakage_check()

        model.unit_emb.initialize_vocab(train_dataset.get_unit_ids())
        model.session_emb.initialize_vocab(train_dataset.get_session_ids())
        model.load_state_dict(state_dict)
    model.eval()
    model = model.to(device)

    checkpoint_meta = {
        "checkpoint_epoch": int(ckpt.get("epoch", -1)),
        "checkpoint_global_step": int(ckpt.get("global_step", -1)),
    }

    return model, cfg, train_dataset, checkpoint_meta


def run_model(model, batch, device, rollout: bool = False):
    """Run the model in teacher-forced or free-running mode."""
    inputs = {
        k: v.to(device) if isinstance(v, torch.Tensor) else v
        for k, v in batch["model_inputs"].items()
    }
    if rollout:
        return model.generate(**inputs)
    if getattr(model, "requires_target_counts", False):
        inputs["target_counts"] = batch["target_spike_counts"].to(device)
    return model(**inputs)


def evaluate_continuous(
    model,
    cfg,
    train_dataset,
    null_lookup,
    device,
    batch_size=64,
    rollout=False,
    split="valid",
    max_batches=None,
):
    """Continuous mode evaluation: fp-bps (overall + per-bin), R-squared."""
    logger.info("=== Continuous Mode Evaluation ===")

    eval_transforms = (
        hydra.utils.instantiate(cfg.eval_transforms) if cfg.get("eval_transforms") else []
    )
    eval_dataset = Dataset(
        root=cfg.data_root,
        config=cfg.dataset,
        split=split,
        transform=Compose([*eval_transforms, model.tokenize]),
    )
    eval_dataset.disable_data_leakage_check()

    sampling_window_s = cfg.get("sampling_window_s")
    sampling_window_s = model.sequence_length if sampling_window_s is None else float(sampling_window_s)
    if not math.isfinite(sampling_window_s) or sampling_window_s < model.sequence_length - 1e-9:
        raise ValueError("sampling_window_s must cover model.sequence_length")
    sampler = SequentialFixedWindowSampler(
        sampling_intervals=eval_dataset.get_sampling_intervals(),
        window_length=sampling_window_s,
        drop_short=True,
    )

    loader = DataLoader(
        eval_dataset,
        sampler=sampler,
        collate_fn=collate,
        batch_size=batch_size,
        num_workers=0,
    )

    logger.info(f"Continuous eval ({split}): {len(sampler)} samples")

    total_ss_res = torch.zeros((), device=device, dtype=torch.float64)
    total_target_sum = torch.zeros((), device=device, dtype=torch.float64)
    total_target_sq_sum = torch.zeros((), device=device, dtype=torch.float64)
    total_count = torch.zeros((), device=device, dtype=torch.float64)
    total_nll_model = torch.zeros((), device=device, dtype=torch.float64)
    total_nll_null = torch.zeros((), device=device, dtype=torch.float64)
    total_spikes = torch.zeros((), device=device, dtype=torch.float64)
    per_bin_model = None
    per_bin_null = None
    per_bin_spikes = None
    ibl_model_by_unit = None
    ibl_target_by_unit = None
    ibl_count_by_unit = None
    loss_sum = 0.0
    n_batches = 0
    n_samples = 0
    # Per-session fp-bps accumulators: {session_id: [nll_model, nll_null, spikes]}
    session_bps_stats = {}
    # Per-session R² accumulators: {session_id: [ss_res, target_sum, target_sq_sum, count]}
    session_r2_stats = {}

    _pb_null_adj = _per_bin_null_adjustment(model, device)

    with torch.no_grad():
        for batch in islice(loader, max_batches):
            log_rate = run_model(model, batch, device, rollout=rollout)
            target = batch["target_spike_counts"].to(device)
            per_bin_target = batch["target_spike_counts"].to(device)  # use training target for per-bin
            unit_mask = batch["model_inputs"]["target_unit_mask"].to(device)
            T = log_rate.shape[1]

            # Loss
            mask_3d = unit_mask.unsqueeze(1).expand(-1, T, -1)
            loss = (torch.exp(log_rate[mask_3d].clamp(-10, 10))
                    - target[mask_3d] * log_rate[mask_3d].clamp(-10, 10)).mean()
            loss_sum += loss.item()

            pred_rate = torch.exp(log_rate.clamp(-10, 10))
            ss_res, target_sum, target_sq_sum, count = r2_stats(pred_rate, target, unit_mask)
            total_ss_res += ss_res
            total_target_sum += target_sum
            total_target_sq_sum += target_sq_sum
            total_count += count

            target_unit_index = batch["model_inputs"]["target_unit_index"].to(device)
            max_idx = null_lookup.shape[0] - 1
            null_log_rates = null_lookup[target_unit_index.clamp(0, max_idx)]

            nll_model_sum, nll_null_sum, spikes_sum = fp_bps_stats(
                log_rate,
                target,
                null_log_rates,
                unit_mask,
            )
            total_nll_model += nll_model_sum
            total_nll_null += nll_null_sum
            total_spikes += spikes_sum

            # Per-session fp-bps accumulation
            session_ids = batch.get("session_id", None)
            if session_ids is not None:
                nll_model_per_b, nll_null_per_b, spikes_per_b = fp_bps_stats_per_sample(
                    log_rate, target, null_log_rates, unit_mask,
                )
                for b_idx in range(log_rate.shape[0]):
                    sid = session_ids[b_idx] if isinstance(session_ids, list) else str(session_ids[b_idx])
                    if sid not in session_bps_stats:
                        session_bps_stats[sid] = [
                            torch.zeros((), device=device, dtype=torch.float64),
                            torch.zeros((), device=device, dtype=torch.float64),
                            torch.zeros((), device=device, dtype=torch.float64),
                        ]
                    session_bps_stats[sid][0] += nll_model_per_b[b_idx]
                    session_bps_stats[sid][1] += nll_null_per_b[b_idx]
                    session_bps_stats[sid][2] += spikes_per_b[b_idx]

                    # Per-session R² accumulation
                    mask_i = unit_mask[b_idx]  # [N]
                    T_r2 = pred_rate.shape[1]
                    mask_3d_i = mask_i.unsqueeze(0).expand(T_r2, -1)  # [T, N]
                    pred_i = pred_rate[b_idx][mask_3d_i]  # flat
                    tgt_i = target[b_idx][mask_3d_i]      # flat
                    if sid not in session_r2_stats:
                        session_r2_stats[sid] = [
                            torch.zeros((), device=device, dtype=torch.float64),
                            torch.zeros((), device=device, dtype=torch.float64),
                            torch.zeros((), device=device, dtype=torch.float64),
                            torch.zeros((), device=device, dtype=torch.float64),
                        ]
                    session_r2_stats[sid][0] += ((pred_i - tgt_i) ** 2).sum()
                    session_r2_stats[sid][1] += tgt_i.sum()
                    session_r2_stats[sid][2] += (tgt_i ** 2).sum()
                    session_r2_stats[sid][3] += tgt_i.numel()

            per_bin_T = per_bin_target.shape[1]
            pb_model, pb_null, pb_spikes = fp_bps_per_bin_stats(
                log_rate[:, :per_bin_T, :],
                per_bin_target,
                null_log_rates,
                unit_mask,
                per_bin_null_adjustment=_pb_null_adj,
            )
            if per_bin_model is None:
                per_bin_model = pb_model
                per_bin_null = pb_null
                per_bin_spikes = pb_spikes
            else:
                per_bin_model += pb_model
                per_bin_null += pb_null
                per_bin_spikes += pb_spikes

            unique_ids, ibl_model, ibl_target, ibl_count = ibl_mtm_bps_batch_stats(
                log_rate,
                target,
                target_unit_index,
                unit_mask,
            )
            if unique_ids.numel() > 0:
                size = int(unique_ids.max().item()) + 1
                ibl_model_by_unit = _ensure_unit_buffer_size(ibl_model_by_unit, size, device)
                ibl_target_by_unit = _ensure_unit_buffer_size(ibl_target_by_unit, size, device)
                ibl_count_by_unit = _ensure_unit_buffer_size(ibl_count_by_unit, size, device)
                ibl_model_by_unit[unique_ids] += ibl_model
                ibl_target_by_unit[unique_ids] += ibl_target
                ibl_count_by_unit[unique_ids] += ibl_count

            n_batches += 1
            n_samples += int(log_rate.shape[0])

    mean_bps = finalize_fp_bps_from_stats(total_nll_model, total_nll_null, total_spikes)
    ibl_bps = finalize_ibl_mtm_bps_from_stats(
        ibl_model_by_unit if ibl_model_by_unit is not None else torch.empty(0, device=device, dtype=torch.float64),
        ibl_target_by_unit if ibl_target_by_unit is not None else torch.empty(0, device=device, dtype=torch.float64),
        ibl_count_by_unit if ibl_count_by_unit is not None else torch.empty(0, device=device, dtype=torch.float64),
    )
    mean_r2 = finalize_r2_from_stats(
        total_ss_res,
        total_target_sum,
        total_target_sq_sum,
        total_count,
    )
    mean_loss = loss_sum / max(n_batches, 1)
    per_bin_bps = finalize_fp_bps_per_bin_from_stats(
        per_bin_model,
        per_bin_null,
        per_bin_spikes,
    )
    per_bin_mean = {t: float(per_bin_bps[t]) for t in range(per_bin_bps.shape[0])}
    per_bin_meta = _training_bin_metadata(model)

    logger.info(f"  fp-bps = {float(mean_bps):.4f}")
    logger.info(f"  ibl-mtm-bps = {float(ibl_bps):.4f}")
    logger.info(f"  R2 = {float(mean_r2):.4f}")
    logger.info(f"  val_loss = {mean_loss:.4f}")
    logger.info(f"  per-bin fp-bps: {[f'{v:.3f}' for v in per_bin_mean.values()]}")
    if per_bin_meta["per_bin_policy"] == "training_grid_floor_clip":
        logger.info(
            "  per-bin policy: %s (%d bins spanning %dms; widths %.3f-%.3fms)",
            per_bin_meta["per_bin_policy"],
            per_bin_bps.shape[0],
            per_bin_meta["per_bin_covered_window_ms"],
            min(per_bin_meta["per_bin_bin_widths_ms"]),
            max(per_bin_meta["per_bin_bin_widths_ms"]),
        )
    elif per_bin_meta["per_bin_excluded_tail_ms"] > 0:
        logger.info(
            "  per-bin policy: %s (%d bins x %dms = %dms covered, %dms tail excluded)",
            per_bin_meta["per_bin_policy"],
            per_bin_bps.shape[0],
            int(round(model.bin_size * 1000)),
            per_bin_meta["per_bin_covered_window_ms"],
            per_bin_meta["per_bin_excluded_tail_ms"],
        )

    # Finalize per-session fp-bps
    per_session_fp_bps = {}
    for sid, (s_nll_model, s_nll_null, s_spikes) in session_bps_stats.items():
        per_session_fp_bps[sid] = float(
            finalize_fp_bps_from_stats(s_nll_model, s_nll_null, s_spikes)
        )

    # Finalize per-session R²
    per_session_r2 = {}
    for sid, (s_ss_res, s_tgt_sum, s_tgt_sq_sum, s_count) in session_r2_stats.items():
        per_session_r2[sid] = float(
            finalize_r2_from_stats(s_ss_res, s_tgt_sum, s_tgt_sq_sum, s_count)
        )

    # Compute summary statistics across sessions
    session_summary = {}
    if per_session_fp_bps:
        vals = np.array(list(per_session_fp_bps.values()))
        n_sessions = len(vals)
        session_summary = {
            "n_sessions": n_sessions,
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1)) if n_sessions > 1 else 0.0,
            "sem": float(np.std(vals, ddof=1) / np.sqrt(n_sessions)) if n_sessions > 1 else 0.0,
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
        }
        logger.info(
            "  per-session fp-bps: mean=%.4f +/- %.4f (SEM, n=%d)",
            session_summary["mean"], session_summary["sem"], n_sessions,
        )

    # R² session summary
    r2_session_summary = {}
    if per_session_r2:
        r2_vals = np.array(list(per_session_r2.values()))
        n_r2 = len(r2_vals)
        r2_session_summary = {
            "n_sessions": n_r2,
            "mean": float(np.mean(r2_vals)),
            "std": float(np.std(r2_vals, ddof=1)) if n_r2 > 1 else 0.0,
            "sem": float(np.std(r2_vals, ddof=1) / np.sqrt(n_r2)) if n_r2 > 1 else 0.0,
        }
        logger.info(
            "  per-session R2: mean=%.4f +/- %.4f (SEM, n=%d)",
            r2_session_summary["mean"], r2_session_summary["sem"], n_r2,
        )

    return {
        "fp_bps": float(mean_bps),
        "ibl_mtm_bps": float(ibl_bps),
        "r2": float(mean_r2),
        "val_loss": float(mean_loss),
        "per_bin_fp_bps": {str(k): float(v) for k, v in per_bin_mean.items()},
        "per_session_fp_bps": per_session_fp_bps,
        "session_summary": session_summary,
        "per_session_r2": per_session_r2,
        "r2_session_summary": r2_session_summary,
        "n_samples": n_samples,
        "available_samples": len(sampler),
        "split": split,
        **per_bin_meta,
    }


def evaluate_trial_aligned(model, cfg, train_dataset, null_lookup, device,
                           batch_size=16, sigma_bins=1, rollout=False, split="valid", max_batches=None):
    """Trial-aligned evaluation: per-neuron PSTH-R-squared by target direction."""
    logger.info("=== Trial-Aligned Evaluation (per-neuron PSTH-R2) ===")

    eval_transforms = (
        hydra.utils.instantiate(cfg.eval_transforms) if cfg.get("eval_transforms") else []
    )
    eval_dataset = Dataset(
        root=cfg.data_root,
        config=cfg.dataset,
        split=split,
        transform=Compose([*eval_transforms, model.tokenize]),
    )
    eval_dataset.disable_data_leakage_check()

    try:
        trial_info = eval_dataset.get_trial_intervals(split=split)
    except AttributeError as exc:
        logger.warning(
            "Trial-aligned metadata unavailable for split=%s; recording auxiliary "
            "PSTH-R2 as not applicable: %s",
            split,
            exc,
        )
        return {
            "status": "not_applicable_missing_trial_metadata",
            "reason": str(exc),
            "split": split,
            "rollout": bool(rollout),
        }
    sampler = TrialAlignedSampler(
        trial_info=trial_info,
        obs_window=model.hist_window,
        pred_window=model.pred_window,
        shuffle=False,
    )

    loader = DataLoader(
        eval_dataset,
        sampler=sampler,
        collate_fn=collate,
        batch_size=batch_size,
        num_workers=0,
    )

    logger.info(f"Trial-aligned eval ({split}): {len(sampler)} trials")

    pred_by_group = defaultdict(list)
    true_by_group = defaultdict(list)
    trials_per_target = defaultdict(int)
    total_nll_model = torch.zeros((), device=device, dtype=torch.float64)
    total_nll_null = torch.zeros((), device=device, dtype=torch.float64)
    total_spikes = torch.zeros((), device=device, dtype=torch.float64)
    # Per-session fp-bps accumulators for trial-aligned mode
    trial_session_bps_stats = {}
    n_trials = 0

    with torch.no_grad():
        for batch in islice(loader, max_batches):
            log_rate = run_model(model, batch, device, rollout=rollout)
            n_trials += int(log_rate.shape[0])
            pred_rate = torch.exp(log_rate.clamp(-10, 10)).cpu()
            target = batch["target_spike_counts"].cpu()
            unit_mask = batch["model_inputs"]["target_unit_mask"].cpu()

            target_unit_index = batch["model_inputs"]["target_unit_index"].to(device)
            max_idx = null_lookup.shape[0] - 1
            null_log_rates = null_lookup[target_unit_index.clamp(0, max_idx)]
            nll_model_sum, nll_null_sum, spikes_sum = fp_bps_stats(
                log_rate,
                batch["target_spike_counts"].to(device),
                null_log_rates,
                batch["model_inputs"]["target_unit_mask"].to(device),
            )
            total_nll_model += nll_model_sum
            total_nll_null += nll_null_sum
            total_spikes += spikes_sum

            # Per-session fp-bps accumulation (trial-aligned)
            batch_session_ids = batch.get("session_id", None)
            if batch_session_ids is not None:
                nll_model_per_b, nll_null_per_b, spikes_per_b = fp_bps_stats_per_sample(
                    log_rate,
                    batch["target_spike_counts"].to(device),
                    null_log_rates,
                    batch["model_inputs"]["target_unit_mask"].to(device),
                )
                for b_idx in range(log_rate.shape[0]):
                    sid = batch_session_ids[b_idx] if isinstance(batch_session_ids, list) else str(batch_session_ids[b_idx])
                    if sid not in trial_session_bps_stats:
                        trial_session_bps_stats[sid] = [
                            torch.zeros((), device=device, dtype=torch.float64),
                            torch.zeros((), device=device, dtype=torch.float64),
                            torch.zeros((), device=device, dtype=torch.float64),
                        ]
                    trial_session_bps_stats[sid][0] += nll_model_per_b[b_idx]
                    trial_session_bps_stats[sid][1] += nll_null_per_b[b_idx]
                    trial_session_bps_stats[sid][2] += spikes_per_b[b_idx]

            target_ids = batch.get("trial_target_id", None)
            session_ids = batch.get("session_id", None)
            if target_ids is None:
                continue
            if session_ids is None:
                logger.warning("No session_id in batch, skipping PSTH grouping")
                continue

            B, T, N = pred_rate.shape
            for i in range(B):
                tid = int(target_ids[i])
                session_id = session_ids[i]
                mask_i = unit_mask[i]  # [N]
                if mask_i.sum().item() == 0:
                    continue
                group_key = (session_id, tid)
                pred_by_group[group_key].append(pred_rate[i][:, mask_i])
                true_by_group[group_key].append(target[i][:, mask_i])
                trials_per_target[str(tid)] += 1

    # Finalize per-session trial fp-bps
    trial_per_session_fp_bps = {}
    for sid, (s_nll_model, s_nll_null, s_spikes) in trial_session_bps_stats.items():
        trial_per_session_fp_bps[sid] = float(
            finalize_fp_bps_from_stats(s_nll_model, s_nll_null, s_spikes)
        )

    trial_session_summary = {}
    if trial_per_session_fp_bps:
        vals = np.array(list(trial_per_session_fp_bps.values()))
        n_sessions = len(vals)
        trial_session_summary = {
            "n_sessions": n_sessions,
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1)) if n_sessions > 1 else 0.0,
            "sem": float(np.std(vals, ddof=1) / np.sqrt(n_sessions)) if n_sessions > 1 else 0.0,
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
        }
        logger.info(
            "  per-session trial fp-bps: mean=%.4f +/- %.4f (SEM, n=%d)",
            trial_session_summary["mean"], trial_session_summary["sem"], n_sessions,
        )

    results = {
        "trial_fp_bps": float(
            finalize_fp_bps_from_stats(total_nll_model, total_nll_null, total_spikes)
        ) if total_spikes > 0 else 0.0,
        "n_trials": n_trials,
        "available_trials": len(sampler),
        "split": split,
        "per_session_fp_bps": trial_per_session_fp_bps,
        "session_summary": trial_session_summary,
    }

    if pred_by_group:
        pred_stacked = {}
        true_stacked = {}
        per_target_r2 = {}

        for group_key in sorted(pred_by_group.keys()):
            pred_stacked[group_key] = torch.stack(pred_by_group[group_key])
            true_stacked[group_key] = torch.stack(true_by_group[group_key])
            session_id, tid = group_key
            logger.info(
                f"  Session {session_id}, Target {tid}: "
                f"{pred_stacked[group_key].shape[0]} trials"
            )

        overall_r2 = float(psth_r2(pred_stacked, true_stacked, sigma_bins=sigma_bins))

        target_ids = sorted({tid for _, tid in pred_stacked.keys()})
        for tid in target_ids:
            pred_sub = {
                key: value
                for key, value in pred_stacked.items()
                if key[1] == tid
            }
            true_sub = {
                key: value
                for key, value in true_stacked.items()
                if key[1] == tid
            }
            per_target_r2[str(tid)] = float(
                psth_r2(pred_sub, true_sub, sigma_bins=sigma_bins)
            )

        results["per_neuron_psth_r2"] = overall_r2
        results["per_target_per_neuron_psth_r2"] = per_target_r2
        results["trials_per_target"] = dict(trials_per_target)
        logger.info(f"  Overall per-neuron PSTH-R2 = {overall_r2:.4f}")
        logger.info(f"  Per-target per-neuron PSTH-R2: {per_target_r2}")
    else:
        results["per_neuron_psth_r2"] = float("nan")
        logger.warning("No trial metadata, per-neuron PSTH-R2 not computed")

    return results


def main():
    parser = argparse.ArgumentParser(description="NeuroHorizon teacher-forced and rollout evaluation")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--checkpoint", type=str, help="Direct checkpoint path")
    group.add_argument("--log-dir", type=str, help="Log directory (auto-finds checkpoint)")
    parser.add_argument(
        "--checkpoint-kind",
        type=str,
        default="best",
        choices=["best", "last"],
        help="Checkpoint alias to resolve when using --log-dir.",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--trial-batch-size", type=int, default=16)
    parser.add_argument("--sigma-bins", type=int, default=1)
    parser.add_argument("--split", type=str, default="valid", choices=["valid", "test"])
    parser.add_argument("--output", type=str, default=None, help="Output JSON path")
    parser.add_argument("--skip-continuous", action="store_true")
    parser.add_argument("--skip-trial", action="store_true")
    parser.add_argument("--rollout", action="store_true", help="Use free-running generate() instead of teacher forcing")
    parser.add_argument("--dataset-override", type=str, default=None, help="Override dataset config YAML path (for cross-subject eval)")
    parser.add_argument("--data-root-override", type=str, default=None, help="Override cfg.data_root from checkpoint/config")
    parser.add_argument("--max-batches", type=int, default=None,
                        help="Limit each evaluation loader for smoke checks; results are partial.")
    args = parser.parse_args()
    if args.max_batches is not None and args.max_batches <= 0:
        parser.error("--max-batches must be positive")
    mode_suffix = "rollout" if args.rollout else "tf"
    if args.output and not args.output.endswith(f"_{mode_suffix}.json"):
        parser.error(f"--output must end in _{mode_suffix}.json")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    # Find checkpoint
    if args.checkpoint:
        ckpt_path = args.checkpoint
        checkpoint_kind = "direct"
    else:
        ckpt_path = find_checkpoint(args.log_dir, checkpoint_kind=args.checkpoint_kind)
        checkpoint_kind = args.checkpoint_kind
    logger.info(f"Checkpoint: {ckpt_path}")

    # Load model
    model, cfg, train_dataset, checkpoint_meta = load_model_from_checkpoint(
        ckpt_path,
        device,
        dataset_override=args.dataset_override,
        data_root_override=args.data_root_override,
    )
    logger.info(
        f"Model: pred_window={model.pred_window}s, "
        f"hist_window={model.hist_window}s, "
        f"T_pred_bins={model.T_pred_bins}, "
        f"bin_size={model.bin_size}s"
    )

    # Compute null rates
    logger.info("Computing null rates from training data...")
    null_rates = compute_null_rates(train_dataset, model, model.bin_size)
    null_lookup = build_null_rate_lookup(null_rates, device=device)
    logger.info(f"Null model: {len(null_rates)} neurons")

    results = {
        "checkpoint": ckpt_path,
        "pred_window_ms": int(model.pred_window * 1000),
        "hist_window_ms": int(model.hist_window * 1000),
        "n_pred_bins": model.T_pred_bins,
        "bin_size_ms": int(model.bin_size * 1000),
        "trial_aligned_training": bool(getattr(cfg, "trial_aligned", False)),
        "rollout": bool(args.rollout),
        "eval_mode": "rollout" if args.rollout else "teacher_forced",
        "partial_evaluation": args.max_batches is not None,
        "max_batches": args.max_batches,
        "split": args.split,
        "checkpoint_kind": checkpoint_kind,
        "data_root": str(cfg.data_root),
        **checkpoint_meta,
    }

    if cfg.get("sampling_window_s") is not None:
        results["sampling_window_ms"] = round(float(cfg.sampling_window_s) * 1000)

    # Continuous evaluation
    if not args.skip_continuous:
        cont_results = evaluate_continuous(
            model, cfg, train_dataset, null_lookup, device,
            batch_size=args.batch_size,
            rollout=args.rollout,
            split=args.split,
            max_batches=args.max_batches,
        )
        results["continuous"] = cont_results

    # Trial-aligned evaluation
    if not args.skip_trial:
        trial_results = evaluate_trial_aligned(
            model, cfg, train_dataset, null_lookup, device,
            batch_size=args.trial_batch_size,
            sigma_bins=args.sigma_bins,
            rollout=args.rollout,
            split=args.split,
            max_batches=args.max_batches,
        )
        results["trial_aligned"] = trial_results

    # Print summary
    print("\n" + "=" * 60)
    print(f"EVALUATION SUMMARY")
    print(f"  Model: pred={results['pred_window_ms']}ms, "
          f"obs={results['hist_window_ms']}ms, "
          f"training={'trial-aligned' if results['trial_aligned_training'] else 'continuous'}, "
          f"eval={'rollout' if results['rollout'] else 'teacher-forced'}, "
          f"split={results['split']}")
    print("=" * 60)

    if "continuous" in results:
        c = results["continuous"]
        print(f"\n  [Continuous Mode]")
        print(f"    fp-bps:   {c['fp_bps']:.4f}")
        if c.get("session_summary"):
            ss = c["session_summary"]
            print(f"    fp-bps (per-session): {ss['mean']:.4f} +/- {ss['sem']:.4f} SEM (n={ss['n_sessions']})")
        print(f"    ibl-mtm-bps: {c.get('ibl_mtm_bps', float('nan')):.4f}")
        print(f"    R2:       {c['r2']:.4f}")
        print(f"    val_loss: {c['val_loss']:.4f}")
        bins = c["per_bin_fp_bps"]
        if bins:
            print(f"    per-bin fp-bps (first 5): "
                  f"{', '.join(f'{bins[str(i)]:.3f}' for i in range(min(5, len(bins))))}")

    if "trial_aligned" in results:
        t = results["trial_aligned"]
        print(f"\n  [Trial-Aligned Mode]")
        print(f"    per-neuron PSTH-R2: {t.get('per_neuron_psth_r2', 'N/A')}")
        print(f"    trial fp-bps: {t.get('trial_fp_bps', 'N/A')}")
        if "per_target_per_neuron_psth_r2" in t:
            print(f"    per-target per-neuron PSTH-R2:")
            for tid, r2 in sorted(t["per_target_per_neuron_psth_r2"].items()):
                n = t["trials_per_target"].get(tid, "?")
                print(f"      dir {tid}: R2={r2:.4f} (n={n})")

    print("=" * 60)

    # Save results
    if args.output:
        output_path = args.output
    else:
        ckpt_path_obj = Path(ckpt_path)
        if ckpt_path_obj.parent.name == "checkpoints" and ckpt_path_obj.parent.parent.name == "lightning_logs":
            ckpt_dir = ckpt_path_obj.parent.parent.parent
        elif ckpt_path_obj.parent.name == "checkpoints":
            ckpt_dir = ckpt_path_obj.parent.parent
        else:
            ckpt_dir = ckpt_path_obj.parent
        output_path = str(ckpt_dir / f"{args.split}_results_{mode_suffix}.json")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Results saved to {output_path}")


if __name__ == "__main__":
    main()
