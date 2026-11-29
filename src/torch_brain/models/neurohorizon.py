"""NeuroHorizon model: autoregressive spike prediction with Perceiver encoder.

Based on POYOPlus architecture. Reuses encoder + processor, adds an
autoregressive decoder with either query augmentation (v2 baseline) or
structured prediction memory (1.9 iteration).
"""

import math
from typing import Dict, List, Optional
import logging

import numpy as np
import torch
import torch.nn as nn
from torchtyping import TensorType
from temporaldata import Data

from torch_brain.data import pad, pad8, pad2d, track_mask, track_mask8
from torch_brain.nn import (
    AutoregressiveDecoder,
    Embedding,
    FeedForward,
    InfiniteVocabEmbedding,
    HierarchicalMemoryBank,
    PerNeuronMLPHead,
    PredictionMemoryEncoder,
    RotaryCrossAttention,
    RotarySelfAttention,
    RotaryTimeEmbedding,
    create_causal_mask,
)
from torch_brain.nn.prediction_feedback import build_feedback_encoder
from torch_brain.utils import create_linspace_latent_tokens, create_start_end_unit_tokens

logger = logging.getLogger(__name__)


class NeuroHorizon(nn.Module):
    """NeuroHorizon: autoregressive spike prediction model."""

    def __init__(
        self,
        *,
        sequence_length: float,
        pred_window: float = 0.250,
        bin_size: float = 0.020,
        latent_step: float = 0.05,
        num_latents_per_step: int = 64,
        dim: int = 512,
        enc_depth: int = 2,
        dec_depth: int = 2,
        dim_head: int = 64,
        cross_heads: int = 2,
        self_heads: int = 8,
        ffn_dropout: float = 0.2,
        lin_dropout: float = 0.4,
        atn_dropout: float = 0.0,
        emb_init_scale: float = 0.02,
        t_min: float = 1e-4,
        t_max: float = 2.0627,
        max_pred_bins: int = 50,
        causal_decoder: bool = True,
        feedback_method: str = "none",
        decoder_variant: str = "query_aug",
        prediction_memory_k: int = 4,
        prediction_memory_heads: int = 4,
        memory_mode: str = "local",
        hierarchical_tail_bins: int = 4,
        hierarchical_segment_stride: int = 5,
        hierarchical_num_global_anchors: int = 2,
        hierarchical_segment_tokens: int = 1,
        hierarchical_use_segment: bool = True,
        prediction_memory_train_mix_prob: float = 0.0,
        prediction_memory_input_dropout: float = 0.0,
        prediction_memory_input_noise_std: float = 0.0,
        prediction_memory_block_dropout: float = 0.0,
        prediction_memory_enabled: bool = True,
        memory_age_decay_lambda: float = 0.0,
        use_session_embedding: bool = False,
        decoder_train_mode: str = "parallel_teacher_forced",
        decoder_rollout_prob_mode: str = "fixed",
        decoder_rollout_prob: float = 0.0,
        decoder_rollout_prob_start: float = 0.0,
        decoder_rollout_prob_end: float = 0.0,
        decoder_rollout_prob_ramp_epochs: int = 0,
        decoder_rollout_detach_predictions: bool = True,
    ):
        super().__init__()

        if sequence_length <= pred_window:
            raise ValueError(
                f"sequence_length ({sequence_length}) must be > pred_window ({pred_window})"
            )
        if decoder_variant not in {
            "query_aug",
            "prediction_memory",
            "local_prediction_memory",
        }:
            raise ValueError(
                "Unknown decoder_variant="
                f"{decoder_variant!r}; choose 'query_aug', 'prediction_memory', "
                "or 'local_prediction_memory'"
            )
        if memory_mode not in {"local", "hierarchical"}:
            raise ValueError("memory_mode must be 'local' or 'hierarchical'")
        if hierarchical_tail_bins < 0:
            raise ValueError("hierarchical_tail_bins must be >= 0")
        if hierarchical_tail_bins == 0 and not hierarchical_use_segment:
            raise ValueError(
                "hierarchical_tail_bins=0 requires hierarchical_use_segment=true "
                "(otherwise the prediction memory bundle has no tokens)"
            )
        if hierarchical_segment_stride <= 0:
            raise ValueError("hierarchical_segment_stride must be > 0")
        if hierarchical_num_global_anchors < 0:
            raise ValueError("hierarchical_num_global_anchors must be >= 0")
        if hierarchical_segment_tokens <= 0:
            raise ValueError("hierarchical_segment_tokens must be > 0")
        if memory_mode == "hierarchical" and decoder_variant != "local_prediction_memory":
            raise ValueError(
                "memory_mode='hierarchical' currently requires "
                "decoder_variant='local_prediction_memory'"
            )

        self.sequence_length = sequence_length
        self.pred_window = pred_window
        self.hist_window = sequence_length - pred_window
        self.bin_size = bin_size
        pred_bin_ratio = pred_window / bin_size
        self.T_pred_bins = int(round(pred_bin_ratio))
        self.has_partial_pred_bin = not np.isclose(
            pred_bin_ratio,
            self.T_pred_bins,
            atol=1e-6,
        )
        if self.T_pred_bins == 1:
            self.pred_bin_centers_s = np.array([pred_window / 2], dtype=np.float32)
        else:
            self.pred_bin_centers_s = np.linspace(
                self.bin_size / 2,
                pred_window - self.bin_size / 2,
                self.T_pred_bins,
                dtype=np.float32,
            )
        self.pred_bin_edges_s = np.empty(self.T_pred_bins + 1, dtype=np.float32)
        self.pred_bin_edges_s[0] = 0.0
        self.pred_bin_edges_s[-1] = pred_window
        if self.T_pred_bins > 1:
            self.pred_bin_edges_s[1:-1] = 0.5 * (
                self.pred_bin_centers_s[:-1] + self.pred_bin_centers_s[1:]
            )
        self.pred_bin_widths_s = np.diff(self.pred_bin_edges_s)
        self.has_nonuniform_pred_bins = not np.allclose(
            self.pred_bin_widths_s,
            self.bin_size,
            atol=1e-6,
            rtol=0.0,
        )
        if self.has_partial_pred_bin:
            logger.warning(
                "pred_window=%.3fs is not an integer multiple of bin_size=%.3fs; "
                "overall metrics still use the legacy full-window target assignment, "
                "while per-bin analysis will use the model-native %d-bin grid induced "
                "by bin_timestamps. Native bin widths span %.3f-%.3fms. "
                "Current ratio=%.6f -> T_pred_bins=%d.",
                pred_window,
                bin_size,
                self.T_pred_bins,
                float(self.pred_bin_widths_s.min()) * 1000,
                float(self.pred_bin_widths_s.max()) * 1000,
                pred_bin_ratio,
                self.T_pred_bins,
            )
        self.latent_step = latent_step
        self.num_latents_per_step = num_latents_per_step
        self.dim = dim
        self.decoder_variant = decoder_variant
        self.feedback_method = feedback_method
        self.prediction_memory_k = prediction_memory_k
        self.memory_mode = memory_mode
        self.hierarchical_tail_bins = hierarchical_tail_bins
        self.hierarchical_segment_stride = hierarchical_segment_stride
        self.hierarchical_num_global_anchors = hierarchical_num_global_anchors
        self.hierarchical_segment_tokens = hierarchical_segment_tokens
        self.hierarchical_use_segment = hierarchical_use_segment
        if not 0.0 <= prediction_memory_train_mix_prob <= 1.0:
            raise ValueError("prediction_memory_train_mix_prob must be in [0, 1]")
        if not 0.0 <= prediction_memory_input_dropout < 1.0:
            raise ValueError("prediction_memory_input_dropout must be in [0, 1)")
        if prediction_memory_input_noise_std < 0.0:
            raise ValueError("prediction_memory_input_noise_std must be >= 0")
        if not 0.0 <= prediction_memory_block_dropout < 1.0:
            raise ValueError("prediction_memory_block_dropout must be in [0, 1)")
        if not isinstance(prediction_memory_enabled, bool):
            raise ValueError("prediction_memory_enabled must be a bool")
        if (
            not prediction_memory_enabled
            and decoder_variant not in {"prediction_memory", "local_prediction_memory"}
        ):
            raise ValueError(
                "prediction_memory_enabled=false requires a prediction-memory decoder"
            )
        if memory_age_decay_lambda < 0.0:
            raise ValueError("memory_age_decay_lambda must be >= 0")
        if decoder_train_mode not in {"parallel_teacher_forced", "scheduled_sampling"}:
            raise ValueError(
                "decoder_train_mode must be 'parallel_teacher_forced' or 'scheduled_sampling'"
            )
        if decoder_rollout_prob_mode not in {"fixed", "linear_ramp"}:
            raise ValueError("decoder_rollout_prob_mode must be 'fixed' or 'linear_ramp'")
        for name, value in {
            "decoder_rollout_prob": decoder_rollout_prob,
            "decoder_rollout_prob_start": decoder_rollout_prob_start,
            "decoder_rollout_prob_end": decoder_rollout_prob_end,
        }.items():
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if decoder_rollout_prob_ramp_epochs < 0:
            raise ValueError("decoder_rollout_prob_ramp_epochs must be >= 0")
        if decoder_rollout_prob_end < decoder_rollout_prob_start:
            raise ValueError(
                "decoder_rollout_prob_end must be >= decoder_rollout_prob_start"
            )
        self.prediction_memory_train_mix_prob = prediction_memory_train_mix_prob
        self.prediction_memory_input_dropout = prediction_memory_input_dropout
        self.prediction_memory_input_noise_std = prediction_memory_input_noise_std
        self.prediction_memory_block_dropout = prediction_memory_block_dropout
        self.prediction_memory_enabled = prediction_memory_enabled
        self.memory_age_decay_lambda = memory_age_decay_lambda
        self.use_session_embedding = use_session_embedding
        self.decoder_train_mode = decoder_train_mode
        self.decoder_rollout_prob_mode = decoder_rollout_prob_mode
        self.decoder_rollout_prob = decoder_rollout_prob
        self.decoder_rollout_prob_start = decoder_rollout_prob_start
        self.decoder_rollout_prob_end = decoder_rollout_prob_end
        self.decoder_rollout_prob_ramp_epochs = decoder_rollout_prob_ramp_epochs
        self.decoder_rollout_detach_predictions = decoder_rollout_detach_predictions
        self.requires_target_counts = (
            decoder_variant in {"prediction_memory", "local_prediction_memory"}
            or feedback_method != "none"
        )
        self.supports_decoder_scheduled_sampling = self.requires_target_counts
        if self.decoder_train_mode == "scheduled_sampling" and not self.supports_decoder_scheduled_sampling:
            raise ValueError(
                "decoder scheduled sampling requires an explicit conditioning path; "
                "feedback_method='none' with decoder_variant='query_aug' is unsupported"
            )
        initial_rollout_prob = (
            decoder_rollout_prob
            if decoder_rollout_prob_mode == "fixed"
            else decoder_rollout_prob_start
        )
        self.current_decoder_rollout_prob = float(initial_rollout_prob)
        self.uses_prediction_memory = decoder_variant in {
            "prediction_memory",
            "local_prediction_memory",
        }
        self.uses_hierarchical_memory = (
            self.uses_prediction_memory and self.memory_mode == "hierarchical"
        )
        self.active_prediction_memory = (
            self.uses_prediction_memory and self.prediction_memory_enabled
        )

        self.unit_emb = InfiniteVocabEmbedding(dim, init_scale=emb_init_scale)
        self.session_emb = InfiniteVocabEmbedding(dim, init_scale=emb_init_scale)
        self.token_type_emb = Embedding(4, dim, init_scale=emb_init_scale)
        self.latent_emb = Embedding(num_latents_per_step, dim, init_scale=emb_init_scale)
        self.rotary_emb = RotaryTimeEmbedding(
            head_dim=dim_head,
            rotate_dim=dim_head // 2,
            t_min=t_min,
            t_max=t_max,
        )

        self.dropout = nn.Dropout(p=lin_dropout)

        self.enc_atn = RotaryCrossAttention(
            dim=dim,
            heads=cross_heads,
            dropout=atn_dropout,
            dim_head=dim_head,
            rotate_value=True,
        )
        self.enc_ffn = nn.Sequential(
            nn.LayerNorm(dim),
            FeedForward(dim=dim, dropout=ffn_dropout),
        )

        self.proc_layers = nn.ModuleList()
        for _ in range(enc_depth):
            self.proc_layers.append(
                nn.Sequential(
                    RotarySelfAttention(
                        dim=dim,
                        heads=self_heads,
                        dropout=atn_dropout,
                        dim_head=dim_head,
                        rotate_value=True,
                    ),
                    nn.Sequential(
                        nn.LayerNorm(dim),
                        FeedForward(dim=dim, dropout=ffn_dropout),
                    ),
                )
            )

        self.bin_emb = nn.Parameter(torch.randn(1, max_pred_bins, dim) * emb_init_scale)
        self.ar_decoder = AutoregressiveDecoder(
            dim=dim,
            depth=dec_depth,
            dim_head=dim_head,
            cross_heads=cross_heads,
            self_heads=self_heads,
            ffn_dropout=ffn_dropout,
            atn_dropout=atn_dropout,
            causal=causal_decoder,
        )
        self.head = PerNeuronMLPHead(dim)

        if self.uses_prediction_memory:
            self.feedback_encoder = None
            if self.uses_hierarchical_memory:
                _effective_seg_tokens = hierarchical_segment_tokens if hierarchical_use_segment else 0
                _effective_global_tokens = hierarchical_num_global_anchors
                self.hierarchical_memory_bank = HierarchicalMemoryBank(
                    dim=dim,
                    tail_tokens=prediction_memory_k,
                    segment_tokens=_effective_seg_tokens,
                    global_tokens=_effective_global_tokens,
                    num_heads=prediction_memory_heads,
                    init_scale=emb_init_scale,
                )
                self.prediction_memory_encoder = None
            else:
                self.hierarchical_memory_bank = None
                self.prediction_memory_encoder = PredictionMemoryEncoder(
                    dim=dim,
                    num_memory_tokens=prediction_memory_k,
                    num_heads=prediction_memory_heads,
                )
        else:
            self.hierarchical_memory_bank = None
            self.prediction_memory_encoder = None
            if feedback_method != "none":
                self.feedback_encoder = build_feedback_encoder(feedback_method, dim)
            else:
                self.feedback_encoder = None

    def set_decoder_rollout_prob(self, rollout_prob: float):
        if not 0.0 <= rollout_prob <= 1.0:
            raise ValueError("rollout_prob must be in [0, 1]")
        self.current_decoder_rollout_prob = float(rollout_prob)

    def _encode_history(
        self,
        input_unit_index,
        input_timestamps,
        input_token_type,
        input_mask,
        latent_index,
        latent_timestamps,
    ):
        inputs = self.unit_emb(input_unit_index) + self.token_type_emb(input_token_type)
        input_time_emb = self.rotary_emb(input_timestamps)

        latents = self.latent_emb(latent_index)
        latent_time_emb = self.rotary_emb(latent_timestamps)

        latents = latents + self.enc_atn(
            latents,
            inputs,
            latent_time_emb,
            input_time_emb,
            input_mask,
        )
        latents = latents + self.enc_ffn(latents)

        for self_attn, self_ff in self.proc_layers:
            latents = latents + self.dropout(self_attn(latents, latent_time_emb))
            latents = latents + self.dropout(self_ff(latents))

        return latents, latent_time_emb

    def _build_query_aug_feedback(self, target_counts, target_unit_index, target_unit_mask):
        if self.feedback_encoder is None or target_counts is None:
            return None

        unit_embs = self.unit_emb(target_unit_index)
        B, T_pred, N = target_counts.shape
        shifted_counts = torch.cat(
            [
                torch.zeros(B, 1, N, device=target_counts.device, dtype=target_counts.dtype),
                target_counts[:, :-1, :],
            ],
            dim=1,
        )

        BT = B * T_pred
        counts_flat = shifted_counts.reshape(BT, N)
        unit_flat = unit_embs.unsqueeze(1).expand(B, T_pred, -1, -1).reshape(BT, N, self.dim)
        mask_flat = None
        if target_unit_mask is not None:
            mask_flat = target_unit_mask.unsqueeze(1).expand(B, T_pred, -1).reshape(BT, N)

        feedback_flat = self.feedback_encoder(counts_flat, unit_flat, mask_flat)
        return feedback_flat.reshape(B, T_pred, self.dim)

    def _build_feedback_from_history(self, history_counts, unit_embs, target_unit_mask):
        if self.feedback_encoder is None:
            return None

        batch_size = unit_embs.shape[0]
        history_len = len(history_counts) + 1
        feedback_tokens = [
            torch.zeros(
                batch_size,
                self.dim,
                device=unit_embs.device,
                dtype=unit_embs.dtype,
            )
        ]
        for counts in history_counts:
            feedback_tokens.append(
                self.feedback_encoder(counts, unit_embs, target_unit_mask)
            )
        feedback = torch.stack(feedback_tokens, dim=1)
        if feedback.shape[1] != history_len:
            raise RuntimeError("feedback history length mismatch")
        return feedback

    def _encode_counts_to_memory_tokens(
        self,
        counts,
        unit_embs,
        unit_mask,
        *,
        encoder=None,
    ):
        memory_encoder = encoder if encoder is not None else self.prediction_memory_encoder
        if memory_encoder is None:
            raise RuntimeError("memory encoder is not initialized")
        counts = torch.log1p(counts.clamp_min(0.0))
        if self.training and self.prediction_memory_input_noise_std > 0:
            counts = counts + torch.randn_like(counts) * self.prediction_memory_input_noise_std
        if self.training and self.prediction_memory_input_dropout > 0:
            keep_mask = (
                torch.rand_like(counts) >= self.prediction_memory_input_dropout
            ).to(counts.dtype)
            counts = counts * keep_mask
        return memory_encoder(counts, unit_embs, unit_mask)

    def _build_shifted_time_emb(self, bin_time_emb):
        return torch.cat(
            [
                torch.zeros_like(bin_time_emb[:, :1, :]),
                bin_time_emb[:, :-1, :],
            ],
            dim=1,
        )

    def _build_hierarchical_prediction_memory(
        self,
        shifted_counts,
        unit_embs,
        unit_mask,
        shifted_time_emb,
    ):
        if self.hierarchical_memory_bank is None:
            raise RuntimeError("hierarchical_memory_bank is not initialized")

        B, T_cur, N = shifted_counts.shape
        device = shifted_counts.device
        dtype = unit_embs.dtype

        use_segment = self.hierarchical_use_segment
        use_global = self.hierarchical_num_global_anchors > 0

        if use_segment:
            max_segments = max(1, math.ceil(max(T_cur - 1, 1) / self.hierarchical_segment_stride))
            seg_token_count = max_segments * self.hierarchical_segment_tokens
        else:
            max_segments = 0
            seg_token_count = 0

        global_token_count = self.hierarchical_num_global_anchors if use_global else 0
        tail_token_count = self.hierarchical_tail_bins * self.prediction_memory_k
        bundle_tokens = global_token_count + seg_token_count + tail_token_count

        memory_blocks = torch.zeros(B, T_cur, bundle_tokens, self.dim, device=device, dtype=dtype)
        time_dim = shifted_time_emb.shape[-1]
        time_blocks = torch.zeros(B, T_cur, bundle_tokens, time_dim, device=device, dtype=dtype)
        block_mask = torch.zeros(T_cur, bundle_tokens, device=device, dtype=torch.bool)

        # Encode tail tokens (already batched, efficient — unchanged)
        # Skip entirely when hierarchical_tail_bins=0 (segment-only ablation): no tail slots
        # in the bundle (tail_token_count = tail_bins * k = 0), so encoding is wasted compute.
        tail_tokens = None
        tail_time = None
        if T_cur > 1 and self.hierarchical_tail_bins > 0:
            history_counts = shifted_counts[:, 1:, :]
            BT = B * (T_cur - 1)
            unit_flat = unit_embs.unsqueeze(1).expand(B, T_cur - 1, -1, -1).reshape(
                BT, N, self.dim
            )
            mask_flat = None
            if unit_mask is not None:
                mask_flat = unit_mask.unsqueeze(1).expand(B, T_cur - 1, -1).reshape(BT, N)
            tail_flat = self._encode_counts_to_memory_tokens(
                history_counts.reshape(BT, N),
                unit_flat,
                mask_flat,
                encoder=self.hierarchical_memory_bank.tail_encoder,
            )
            tail_tokens = self.hierarchical_memory_bank.add_tail_role(
                tail_flat.reshape(B, T_cur - 1, self.prediction_memory_k, self.dim)
            )
            tail_time = shifted_time_emb[:, 1:, :]

        # Layout: [global | segment | tail]
        global_slice = slice(0, global_token_count)
        segment_start = global_slice.stop
        tail_start = segment_start + seg_token_count

        # For q=0, only a minimal mask entry
        if global_token_count > 0:
            block_mask[0, global_slice.start] = True

        # ====== Vectorized segment encoding (replaces O(T^2) loop) ======
        stride = self.hierarchical_segment_stride
        seg_tok = self.hierarchical_segment_tokens

        if use_segment and T_cur > 1:
            T_hist = T_cur - 1  # number of history bins

            # Step 1: Prefix sums for O(1) segment mean computation
            prefix_counts = shifted_counts[:, 1:, :]  # [B, T_hist, N]
            cumsum = torch.zeros(
                B, T_hist + 1, N, device=device, dtype=prefix_counts.dtype
            )
            cumsum[:, 1:, :] = torch.cumsum(prefix_counts, dim=1)

            # Step 2: Enumerate all unique segments
            # For group g, lengths 1..min(stride, T_hist - g*stride) are the variants
            num_groups = math.ceil(T_hist / stride)
            unique_starts = []
            unique_ends = []
            group_offsets = [0]

            for g in range(num_groups):
                g_start = g * stride
                g_max = min(g_start + stride, T_hist)
                num_variants = g_max - g_start
                for length in range(1, num_variants + 1):
                    unique_starts.append(g_start)
                    unique_ends.append(g_start + length)
                group_offsets.append(group_offsets[-1] + num_variants)

            S = len(unique_starts)  # = T_cur - 1 unique segments
            starts_t = torch.tensor(unique_starts, device=device, dtype=torch.long)
            ends_t = torch.tensor(unique_ends, device=device, dtype=torch.long)
            lengths_t = (ends_t - starts_t).to(dtype=prefix_counts.dtype)

            # Step 3: Compute all segment means via cumsum differencing
            seg_sums = cumsum[:, ends_t, :] - cumsum[:, starts_t, :]  # [B, S, N]
            seg_means = seg_sums / lengths_t[None, :, None]  # [B, S, N]

            # Step 4: Batch encode ALL unique segments in ONE call
            BS = B * S
            seg_means_flat = seg_means.reshape(BS, N)
            unit_embs_seg = unit_embs.unsqueeze(1).expand(B, S, -1, -1).reshape(
                BS, N, self.dim
            )
            mask_seg = None
            if unit_mask is not None:
                mask_seg = unit_mask.unsqueeze(1).expand(B, S, -1).reshape(BS, N)

            encoded_flat = self._encode_counts_to_memory_tokens(
                seg_means_flat,
                unit_embs_seg,
                mask_seg,
                encoder=self.hierarchical_memory_bank.segment_encoder,
            )  # [BS, seg_tok, D]
            encoded_segments = self.hierarchical_memory_bank.add_segment_role(
                encoded_flat.reshape(B, S, seg_tok, self.dim)
            )  # [B, S, seg_tok, D]

            # Step 5: Compute time embeddings for each unique segment
            seg_time_indices = ends_t - 1  # index into shifted_time_emb[:, 1:, :]
            seg_time = shifted_time_emb[:, 1:, :][:, seg_time_indices, :]  # [B, S, D]
            seg_time_expanded = seg_time.unsqueeze(2).expand(
                -1, -1, seg_tok, -1
            )  # [B, S, seg_tok, D]

            # Step 6: Scatter encoded segments into memory_blocks
            # This loop only does cheap tensor copy (no neural network calls)
            for q in range(1, T_cur):
                n_segs = math.ceil(q / stride)
                for s in range(n_segs):
                    length = min(stride, q - s * stride)
                    uid = group_offsets[s] + (length - 1)
                    slot_s = segment_start + s * seg_tok
                    slot_e = slot_s + seg_tok
                    memory_blocks[:, q, slot_s:slot_e, :] = encoded_segments[:, uid, :, :]
                    time_blocks[:, q, slot_s:slot_e, :] = seg_time_expanded[:, uid, :, :]

                block_mask[q, segment_start : segment_start + n_segs * seg_tok] = True

                # Global processing (if enabled, currently unused for 1000ms)
                if use_global:
                    seg_uids = []
                    for s in range(n_segs):
                        length = min(stride, q - s * stride)
                        seg_uids.append(group_offsets[s] + (length - 1))
                    seg_for_global = encoded_segments[:, seg_uids, :, :].reshape(
                        B, n_segs * seg_tok, self.dim
                    )
                    global_tokens = self.hierarchical_memory_bank.pool_global_tokens(
                        seg_for_global
                    )
                    memory_blocks[:, q, global_slice, :] = global_tokens
                    block_mask[q, global_slice] = True

        # ====== Tail assignment (unchanged, already cheap) ======
        if T_cur > 1 and tail_tokens is not None:
            K = self.prediction_memory_k
            tail_bins = self.hierarchical_tail_bins
            for q in range(1, T_cur):
                available_tail = min(q, tail_bins)
                for tail_slot, step_idx in enumerate(range(q - available_tail, q)):
                    t_start = tail_start + tail_slot * K
                    t_end = t_start + K
                    memory_blocks[:, q, t_start:t_end, :] = tail_tokens[:, step_idx, :, :]
                    time_blocks[:, q, t_start:t_end, :] = tail_time[
                        :, step_idx : step_idx + 1, :
                    ].expand(-1, K, -1)
                    block_mask[q, t_start:t_end] = True

        # ====== Memory age decay (train + inference, structural inductive bias) ======
        if self.memory_age_decay_lambda > 0:
            lam = self.memory_age_decay_lambda
            for q in range(1, T_cur):
                # Segment tokens: decay by distance from segment end to query
                if use_segment and q > 0:
                    n_segs_q = math.ceil(q / stride)
                    for s in range(n_segs_q):
                        length = min(stride, q - s * stride)
                        seg_end = s * stride + length
                        age = q - seg_end
                        if age > 0:
                            decay = math.exp(-lam * age)
                            s_start = segment_start + s * seg_tok
                            s_end = s_start + seg_tok
                            memory_blocks[:, q, s_start:s_end, :] *= decay
                            time_blocks[:, q, s_start:s_end, :] *= decay
                # Tail tokens: decay by position (newest age=1, oldest age=tail_bins)
                available_tail = min(q, self.hierarchical_tail_bins)
                K = self.prediction_memory_k
                for ti in range(available_tail):
                    age = available_tail - ti  # oldest tail slot has highest age
                    decay = math.exp(-lam * age)
                    t_s = tail_start + ti * K
                    t_e = t_s + K
                    memory_blocks[:, q, t_s:t_e, :] *= decay
                    time_blocks[:, q, t_s:t_e, :] *= decay

        # ====== Memory block dropout (training only, regularization) ======
        if self.training and self.prediction_memory_block_dropout > 0:
            drop_mask = (
                torch.rand(T_cur, device=device) < self.prediction_memory_block_dropout
            )
            drop_mask[0] = False  # query 0 has no memory
            for q in range(1, T_cur):
                if drop_mask[q]:
                    memory_blocks[:, q, :, :] = 0.0
                    time_blocks[:, q, :, :] = 0.0
                    block_mask[q, :] = False

        # ====== Flatten and build final mask (unchanged) ======
        prediction_memory = memory_blocks.reshape(B, T_cur * bundle_tokens, self.dim)
        prediction_memory_time_emb = time_blocks.reshape(B, T_cur * bundle_tokens, time_dim)

        prediction_memory_mask = torch.zeros(
            B,
            T_cur,
            T_cur * bundle_tokens,
            device=device,
            dtype=torch.bool,
        )
        for q in range(T_cur):
            start = q * bundle_tokens
            end = start + bundle_tokens
            prediction_memory_mask[:, q, start:end] = block_mask[q].unsqueeze(0)

        return prediction_memory, prediction_memory_time_emb, prediction_memory_mask

    def _build_shifted_memory_counts(self, target_counts, bootstrap_predicted_counts=None):
        B, T_pred, N = target_counts.shape
        shifted_gt = torch.cat(
            [
                torch.zeros(B, 1, N, device=target_counts.device, dtype=target_counts.dtype),
                target_counts[:, :-1, :],
            ],
            dim=1,
        )
        if (
            not self.training
            or self.prediction_memory_train_mix_prob <= 0.0
            or bootstrap_predicted_counts is None
        ):
            return shifted_gt

        if bootstrap_predicted_counts.shape != target_counts.shape:
            raise ValueError(
                "bootstrap_predicted_counts must match target_counts shape, got "
                f"{tuple(bootstrap_predicted_counts.shape)} vs {tuple(target_counts.shape)}"
            )

        shifted_pred = torch.cat(
            [
                torch.zeros(
                    B,
                    1,
                    N,
                    device=bootstrap_predicted_counts.device,
                    dtype=bootstrap_predicted_counts.dtype,
                ),
                bootstrap_predicted_counts[:, :-1, :],
            ],
            dim=1,
        )

        if self.prediction_memory_train_mix_prob >= 1.0:
            return shifted_pred

        mix_mask = torch.rand(
            B,
            T_pred - 1,
            1,
            device=target_counts.device,
        ) < self.prediction_memory_train_mix_prob
        mix_mask = torch.cat(
            [
                torch.zeros(B, 1, 1, device=target_counts.device, dtype=torch.bool),
                mix_mask,
            ],
            dim=1,
        )
        return torch.where(mix_mask, shifted_pred, shifted_gt)

    def _build_prediction_memory_mask(self, num_steps, device, local_only: bool):
        if local_only:
            mask = torch.zeros(
                num_steps,
                num_steps * self.prediction_memory_k,
                dtype=torch.bool,
                device=device,
            )
            for t in range(num_steps):
                start = t * self.prediction_memory_k
                end = start + self.prediction_memory_k
                mask[t, start:end] = True
            return mask

        mask = create_causal_mask(num_steps, device=device)
        return mask.repeat_interleave(self.prediction_memory_k, dim=-1)

    def _build_prediction_memory_time_emb(self, bin_time_emb, local_only: bool):
        if local_only:
            shifted_time_emb = torch.cat(
                [
                    torch.zeros_like(bin_time_emb[:, :1, :]),
                    bin_time_emb[:, :-1, :],
                ],
                dim=1,
            )
        else:
            shifted_time_emb = bin_time_emb

        B, T_pred, _ = shifted_time_emb.shape
        return (
            shifted_time_emb.unsqueeze(2)
            .expand(B, T_pred, self.prediction_memory_k, -1)
            .reshape(B, T_pred * self.prediction_memory_k, -1)
        )

    def _apply_local_block_dropout(
        self,
        prediction_memory: torch.Tensor,
        prediction_memory_mask: torch.Tensor,
        T_cur: int,
    ):
        """Drop whole per-query memory slots during training.

        Mirrors the block dropout applied inside the hierarchical path so the
        local (non-hierarchical) memory path receives the same regularization
        strength. When ``self.training`` is False or
        ``prediction_memory_block_dropout`` is zero this is a no-op.

        Args:
            prediction_memory: [B, T_cur * K, D] flattened memory tensor.
            prediction_memory_mask: [B, T_cur, T_cur * K] boolean mask.
            T_cur: Number of prediction bins.

        Returns:
            The (possibly modified) ``prediction_memory`` and mask. Query 0 has
            no memory content (``memory[:, 0] = 0``) so it is never dropped; a
            random fraction ``prediction_memory_block_dropout`` of the remaining
            queries have their memory slot zeroed and masked out.
        """
        if not self.training or self.prediction_memory_block_dropout <= 0:
            return prediction_memory, prediction_memory_mask
        if T_cur <= 1:
            return prediction_memory, prediction_memory_mask

        B = prediction_memory.shape[0]
        K = self.prediction_memory_k
        D = prediction_memory.shape[-1]
        device = prediction_memory.device

        drop_mask = (
            torch.rand(T_cur, device=device) < self.prediction_memory_block_dropout
        )
        drop_mask[0] = False  # query 0 has no memory
        if not bool(drop_mask.any().item()):
            return prediction_memory, prediction_memory_mask

        memory = prediction_memory.reshape(B, T_cur, K, D)
        memory = memory.clone()
        new_mask = prediction_memory_mask.clone()
        for t in range(1, T_cur):
            if bool(drop_mask[t].item()):
                memory[:, t, :, :] = 0.0
                new_mask[:, t, :] = False
        return memory.reshape(B, T_cur * K, D), new_mask

    def _build_prediction_memory_train(
        self,
        target_counts,
        unit_embs,
        unit_mask,
        bin_time_emb,
        local_only: bool,
        bootstrap_predicted_counts=None,
    ):
        B, T_pred, N = target_counts.shape
        shifted_counts = self._build_shifted_memory_counts(
            target_counts,
            bootstrap_predicted_counts=bootstrap_predicted_counts,
        )

        if self.uses_hierarchical_memory:
            return self._build_hierarchical_prediction_memory(
                shifted_counts,
                unit_embs,
                unit_mask,
                self._build_shifted_time_emb(bin_time_emb),
            )

        BT = B * T_pred
        unit_flat = unit_embs.unsqueeze(1).expand(B, T_pred, -1, -1).reshape(BT, N, self.dim)
        mask_flat = None
        if unit_mask is not None:
            mask_flat = unit_mask.unsqueeze(1).expand(B, T_pred, -1).reshape(BT, N)

        memory_flat = self._encode_counts_to_memory_tokens(
            shifted_counts.reshape(BT, N),
            unit_flat,
            mask_flat,
        )
        memory = memory_flat.reshape(B, T_pred, self.prediction_memory_k, self.dim)
        memory[:, 0] = 0.0

        prediction_memory = memory.reshape(B, T_pred * self.prediction_memory_k, self.dim)
        prediction_memory_time_emb = self._build_prediction_memory_time_emb(
            bin_time_emb,
            local_only=local_only,
        )
        prediction_memory_mask = self._build_prediction_memory_mask(
            T_pred,
            device=target_counts.device,
            local_only=local_only,
        )
        prediction_memory_mask = prediction_memory_mask.unsqueeze(0).expand(B, -1, -1)
        prediction_memory, prediction_memory_mask = self._apply_local_block_dropout(
            prediction_memory,
            prediction_memory_mask,
            T_pred,
        )
        return prediction_memory, prediction_memory_time_emb, prediction_memory_mask

    @torch.no_grad()
    def _bootstrap_prediction_counts(
        self,
        *,
        input_unit_index,
        input_timestamps,
        input_token_type,
        input_mask,
        latent_index,
        latent_timestamps,
        bin_timestamps,
        target_unit_index,
        target_unit_mask,
    ):
        was_training = self.training
        self.eval()
        try:
            bootstrap_log_rate = self.generate(
                input_unit_index=input_unit_index,
                input_timestamps=input_timestamps,
                input_token_type=input_token_type,
                input_mask=input_mask,
                latent_index=latent_index,
                latent_timestamps=latent_timestamps,
                bin_timestamps=bin_timestamps,
                target_unit_index=target_unit_index,
                target_unit_mask=target_unit_mask,
            )
        finally:
            if was_training:
                self.train()
        return torch.exp(bootstrap_log_rate.clamp(-10, 10))

    def _build_prediction_memory_rollout(
        self,
        history_counts,
        unit_embs,
        unit_mask,
        cur_time_emb,
        local_only: bool,
    ):
        B, T_cur, _ = cur_time_emb.shape
        if self.uses_hierarchical_memory:
            if history_counts:
                shifted_counts = torch.cat(
                    [
                        torch.zeros(
                            B,
                            1,
                            unit_embs.shape[1],
                            device=unit_embs.device,
                            dtype=unit_embs.dtype,
                        ),
                        torch.stack(history_counts, dim=1),
                    ],
                    dim=1,
                )
            else:
                shifted_counts = torch.zeros(
                    B,
                    1,
                    unit_embs.shape[1],
                    device=unit_embs.device,
                    dtype=unit_embs.dtype,
                )
            return self._build_hierarchical_prediction_memory(
                shifted_counts,
                unit_embs,
                unit_mask,
                self._build_shifted_time_emb(cur_time_emb),
            )

        zero_memory = torch.zeros(
            B,
            self.prediction_memory_k,
            self.dim,
            device=unit_embs.device,
            dtype=unit_embs.dtype,
        )
        memory_slots = [zero_memory]
        for counts in history_counts:
            memory_slots.append(self._encode_counts_to_memory_tokens(counts, unit_embs, unit_mask))

        memory = torch.stack(memory_slots, dim=1)
        prediction_memory = memory.reshape(B, T_cur * self.prediction_memory_k, self.dim)
        prediction_memory_time_emb = self._build_prediction_memory_time_emb(
            cur_time_emb,
            local_only=local_only,
        )
        prediction_memory_mask = self._build_prediction_memory_mask(
            T_cur,
            device=unit_embs.device,
            local_only=local_only,
        )
        prediction_memory_mask = prediction_memory_mask.unsqueeze(0).expand(B, -1, -1)
        prediction_memory, prediction_memory_mask = self._apply_local_block_dropout(
            prediction_memory,
            prediction_memory_mask,
            T_cur,
        )
        return prediction_memory, prediction_memory_time_emb, prediction_memory_mask

    def _select_decoder_condition_counts(self, target_counts_t, predicted_counts_t):
        predicted_source = (
            predicted_counts_t.detach()
            if self.decoder_rollout_detach_predictions
            else predicted_counts_t
        )
        if not self.training or self.decoder_train_mode != "scheduled_sampling":
            return target_counts_t

        rollout_prob = self.current_decoder_rollout_prob
        if rollout_prob <= 0.0:
            return target_counts_t
        if rollout_prob >= 1.0:
            return predicted_source

        mix_mask = (
            torch.rand(target_counts_t.shape[0], 1, device=target_counts_t.device)
            < rollout_prob
        )
        return torch.where(mix_mask, predicted_source, target_counts_t)

    def _select_memory_source_counts(self, conditioning_counts_t, bootstrap_counts_t=None):
        if (
            not self.training
            or self.prediction_memory_train_mix_prob <= 0.0
            or bootstrap_counts_t is None
        ):
            return conditioning_counts_t

        if self.prediction_memory_train_mix_prob >= 1.0:
            return bootstrap_counts_t

        mix_mask = (
            torch.rand(conditioning_counts_t.shape[0], 1, device=conditioning_counts_t.device)
            < self.prediction_memory_train_mix_prob
        )
        return torch.where(mix_mask, bootstrap_counts_t, conditioning_counts_t)

    def _forward_autoregressive(
        self,
        *,
        input_unit_index,
        input_timestamps,
        input_token_type,
        input_mask,
        latent_index,
        latent_timestamps,
        bin_timestamps,
        target_unit_index,
        target_unit_mask,
        target_counts=None,
        bootstrap_predicted_counts=None,
        session_index=None,
    ) -> TensorType["batch", "n_bins", "n_units"]:
        latents, latent_time_emb = self._encode_history(
            input_unit_index,
            input_timestamps,
            input_token_type,
            input_mask,
            latent_index,
            latent_timestamps,
        )

        if target_counts is not None and target_counts.shape[1] != bin_timestamps.shape[1]:
            raise ValueError(
                "target_counts length must match bin_timestamps length, got "
                f"{target_counts.shape[1]} vs {bin_timestamps.shape[1]}"
            )
        if (
            bootstrap_predicted_counts is not None
            and bootstrap_predicted_counts.shape[1] != bin_timestamps.shape[1]
        ):
            raise ValueError(
                "bootstrap_predicted_counts length must match bin_timestamps length, got "
                f"{bootstrap_predicted_counts.shape[1]} vs {bin_timestamps.shape[1]}"
            )

        B = input_unit_index.shape[0]
        T_pred = bin_timestamps.shape[1]
        unit_embs = self.unit_emb(target_unit_index)

        # Session embedding injection for autoregressive path
        _session_vec = None
        if self.use_session_embedding and session_index is not None:
            _session_vec = self.session_emb(session_index)  # [B, 1, dim]
            if unit_embs.ndim == 2:
                unit_embs = unit_embs.unsqueeze(0).expand(B, -1, -1) + _session_vec
            else:
                unit_embs = unit_embs + _session_vec

        all_log_rates = []
        conditioning_history = []
        memory_history = []

        for t in range(T_pred):
            cur_queries = self.bin_emb[:, : t + 1, :].expand(B, -1, -1).clone()
            if _session_vec is not None:
                cur_queries = cur_queries + _session_vec
            cur_time_emb = self.rotary_emb(bin_timestamps[:, : t + 1])

            feedback = None
            prediction_memory = None
            prediction_memory_time_emb = None
            prediction_memory_mask = None

            if self.active_prediction_memory:
                prediction_memory, prediction_memory_time_emb, prediction_memory_mask = (
                    self._build_prediction_memory_rollout(
                        memory_history,
                        unit_embs,
                        target_unit_mask,
                        cur_time_emb,
                        local_only=self.decoder_variant == "local_prediction_memory",
                    )
                )
            elif self.feedback_encoder is not None:
                feedback = self._build_feedback_from_history(
                    conditioning_history,
                    unit_embs,
                    target_unit_mask,
                )

            cur_repr = self.ar_decoder(
                cur_queries,
                cur_time_emb,
                latents,
                latent_time_emb,
                feedback=feedback,
                prediction_memory=prediction_memory,
                prediction_memory_time_emb=prediction_memory_time_emb,
                prediction_memory_mask=prediction_memory_mask,
            )
            latest_repr = cur_repr[:, -1:, :]
            log_rate_t = self.head(latest_repr, unit_embs)
            all_log_rates.append(log_rate_t)

            predicted_counts_t = torch.exp(log_rate_t.squeeze(1).clamp(-10, 10))
            if target_counts is None:
                conditioning_counts_t = predicted_counts_t
            else:
                conditioning_counts_t = self._select_decoder_condition_counts(
                    target_counts[:, t, :],
                    predicted_counts_t,
                )
            conditioning_history.append(conditioning_counts_t)

            if self.active_prediction_memory:
                bootstrap_counts_t = None
                if bootstrap_predicted_counts is not None:
                    bootstrap_counts_t = bootstrap_predicted_counts[:, t, :]
                memory_history.append(
                    self._select_memory_source_counts(
                        conditioning_counts_t,
                        bootstrap_counts_t=bootstrap_counts_t,
                    )
                )

        return torch.cat(all_log_rates, dim=1)

    def forward(
        self,
        *,
        input_unit_index: TensorType["batch", "n_in", int],
        input_timestamps: TensorType["batch", "n_in", float],
        input_token_type: TensorType["batch", "n_in", int],
        input_mask: Optional[TensorType["batch", "n_in", bool]] = None,
        latent_index: TensorType["batch", "n_latent", int],
        latent_timestamps: TensorType["batch", "n_latent", float],
        bin_timestamps: TensorType["batch", "n_bins", float],
        target_unit_index: TensorType["batch", "n_units", int],
        target_unit_mask: Optional[TensorType["batch", "n_units", bool]] = None,
        target_counts=None,
        session_index=None,
    ) -> TensorType["batch", "n_bins", "n_units"]:
        if self.unit_emb.is_lazy():
            raise ValueError(
                "Unit vocabulary not initialized. Call model.unit_emb.initialize_vocab(unit_ids)"
            )
        if self.requires_target_counts and target_counts is None:
            raise ValueError(
                f"target_counts is required for decoder_variant={self.decoder_variant!r}"
            )

        if self.training and self.decoder_train_mode == "scheduled_sampling":
            bootstrap_predicted_counts = None
            if (
                self.active_prediction_memory
                and self.prediction_memory_train_mix_prob > 0.0
            ):
                bootstrap_predicted_counts = self._bootstrap_prediction_counts(
                    input_unit_index=input_unit_index,
                    input_timestamps=input_timestamps,
                    input_token_type=input_token_type,
                    input_mask=input_mask,
                    latent_index=latent_index,
                    latent_timestamps=latent_timestamps,
                    bin_timestamps=bin_timestamps,
                    target_unit_index=target_unit_index,
                    target_unit_mask=target_unit_mask,
                )
            return self._forward_autoregressive(
                input_unit_index=input_unit_index,
                input_timestamps=input_timestamps,
                input_token_type=input_token_type,
                input_mask=input_mask,
                latent_index=latent_index,
                latent_timestamps=latent_timestamps,
                bin_timestamps=bin_timestamps,
                target_unit_index=target_unit_index,
                target_unit_mask=target_unit_mask,
                target_counts=target_counts,
                bootstrap_predicted_counts=bootstrap_predicted_counts,
                session_index=session_index,
            )

        latents, latent_time_emb = self._encode_history(
            input_unit_index,
            input_timestamps,
            input_token_type,
            input_mask,
            latent_index,
            latent_timestamps,
        )

        B = input_unit_index.shape[0]
        T_pred = bin_timestamps.shape[1]
        bin_queries = self.bin_emb[:, :T_pred, :].expand(B, -1, -1).clone()
        bin_time_emb = self.rotary_emb(bin_timestamps)
        unit_embs = self.unit_emb(target_unit_index)

        # Session embedding injection (E5)
        if self.use_session_embedding and session_index is not None:
            session_vec = self.session_emb(session_index)  # [B, 1, dim]
            bin_queries = bin_queries + session_vec          # broadcast to [B, T_pred, dim]
            if unit_embs.ndim == 2:
                unit_embs = unit_embs.unsqueeze(0).expand(B, -1, -1) + session_vec
            else:
                unit_embs = unit_embs + session_vec          # [B, N, dim] + [B, 1, dim]

        feedback = None
        prediction_memory = None
        prediction_memory_time_emb = None
        prediction_memory_mask = None

        if self.active_prediction_memory:
            bootstrap_predicted_counts = None
            if self.training and self.prediction_memory_train_mix_prob > 0.0:
                bootstrap_predicted_counts = self._bootstrap_prediction_counts(
                    input_unit_index=input_unit_index,
                    input_timestamps=input_timestamps,
                    input_token_type=input_token_type,
                    input_mask=input_mask,
                    latent_index=latent_index,
                    latent_timestamps=latent_timestamps,
                    bin_timestamps=bin_timestamps,
                    target_unit_index=target_unit_index,
                    target_unit_mask=target_unit_mask,
                )
            prediction_memory, prediction_memory_time_emb, prediction_memory_mask = (
                self._build_prediction_memory_train(
                    target_counts,
                    unit_embs,
                    target_unit_mask,
                    bin_time_emb,
                    local_only=self.decoder_variant == "local_prediction_memory",
                    bootstrap_predicted_counts=bootstrap_predicted_counts,
                )
            )
        elif self.feedback_encoder is not None:
            feedback = self._build_query_aug_feedback(
                target_counts,
                target_unit_index,
                target_unit_mask,
            )

        bin_repr = self.ar_decoder(
            bin_queries,
            bin_time_emb,
            latents,
            latent_time_emb,
            feedback=feedback,
            prediction_memory=prediction_memory,
            prediction_memory_time_emb=prediction_memory_time_emb,
            prediction_memory_mask=prediction_memory_mask,
        )
        return self.head(bin_repr, unit_embs)

    @torch.no_grad()
    def generate(
        self,
        *,
        input_unit_index,
        input_timestamps,
        input_token_type,
        input_mask=None,
        latent_index,
        latent_timestamps,
        bin_timestamps,
        target_unit_index,
        target_unit_mask=None,
        session_index=None,
    ):
        if self.unit_emb.is_lazy():
            raise ValueError("Unit vocabulary not initialized.")
        return self._forward_autoregressive(
            input_unit_index=input_unit_index,
            input_timestamps=input_timestamps,
            input_token_type=input_token_type,
            input_mask=input_mask,
            latent_index=latent_index,
            latent_timestamps=latent_timestamps,
            bin_timestamps=bin_timestamps,
            target_unit_index=target_unit_index,
            target_unit_mask=target_unit_mask,
            session_index=session_index,
        )

    def tokenize(self, data: Data) -> Dict:
        hist_end = self.hist_window
        pred_start = hist_end
        pred_end = self.sequence_length

        unit_ids = data.units.id
        N_units = len(unit_ids)
        spike_unit_index = data.spikes.unit_index
        spike_timestamps = data.spikes.timestamps

        hist_mask = spike_timestamps < hist_end
        hist_spike_idx = spike_unit_index[hist_mask]
        hist_spike_ts = spike_timestamps[hist_mask]

        se_token_type, se_unit_idx, se_ts = create_start_end_unit_tokens(unit_ids, 0, hist_end)

        combined_token_type = np.concatenate([se_token_type, np.zeros_like(hist_spike_idx)])
        combined_unit_idx = np.concatenate([se_unit_idx, hist_spike_idx])
        combined_ts = np.concatenate([se_ts, hist_spike_ts])

        local_to_global = np.array(self.unit_emb.tokenizer(unit_ids))
        combined_unit_idx_global = local_to_global[combined_unit_idx]

        latent_index, latent_timestamps = create_linspace_latent_tokens(
            0,
            hist_end,
            step=self.latent_step,
            num_latents_per_step=self.num_latents_per_step,
        )

        pred_mask = (spike_timestamps >= pred_start) & (spike_timestamps < pred_end)
        pred_spike_idx = spike_unit_index[pred_mask]
        pred_spike_ts = spike_timestamps[pred_mask]

        T_bins = self.T_pred_bins
        spike_counts = np.zeros((T_bins, N_units), dtype=np.float32)
        if len(pred_spike_ts) > 0:
            bin_indices = np.floor((pred_spike_ts - pred_start) / self.bin_size).astype(np.int64)
            bin_indices = np.clip(bin_indices, 0, T_bins - 1)
            for b, u in zip(bin_indices, pred_spike_idx):
                spike_counts[b, u] += 1.0

        per_bin_eval_counts = np.zeros((T_bins, N_units), dtype=np.float32)
        if len(pred_spike_ts) > 0:
            per_bin_edges = pred_start + self.pred_bin_edges_s
            per_bin_eval_indices = (
                np.searchsorted(per_bin_edges, pred_spike_ts, side="right") - 1
            ).astype(np.int64)
            valid = (per_bin_eval_indices >= 0) & (per_bin_eval_indices < T_bins)
            for b, u in zip(per_bin_eval_indices[valid], pred_spike_idx[valid]):
                per_bin_eval_counts[b, u] += 1.0

        bin_timestamps = (pred_start + self.pred_bin_centers_s).astype(np.float32)
        global_unit_indices = local_to_global.copy()

        return {
            "model_inputs": {
                "input_unit_index": pad8(combined_unit_idx_global),
                "input_timestamps": pad8(combined_ts),
                "input_token_type": pad8(combined_token_type),
                "input_mask": track_mask8(combined_unit_idx_global),
                "latent_index": latent_index,
                "latent_timestamps": latent_timestamps,
                "bin_timestamps": bin_timestamps,
                "target_unit_index": pad(global_unit_indices),
                "target_unit_mask": track_mask(global_unit_indices),
            },
            **({
                "session_index": torch.tensor(
                    [self.session_emb.word2index[
                        f"{data.brainset.id}/{data.session.id}"
                    ]],
                    dtype=torch.long,
                )
            } if self.use_session_embedding
                and hasattr(self.session_emb, "word2index")
                and f"{data.brainset.id}/{data.session.id}"
                    in self.session_emb.word2index
            else {}),
            "target_spike_counts": pad2d(torch.tensor(spike_counts)),
            "per_bin_eval_target_spike_counts": pad2d(torch.tensor(per_bin_eval_counts)),
            "session_id": data.session.id,
        }
