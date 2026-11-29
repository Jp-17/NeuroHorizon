"""Hierarchical temporal memory primitives for NeuroHorizon.

This module provides a minimal three-level memory bank used by the
NH-v1.2 Phase 2 pilot:

- tail memory: recent per-bin high-fidelity memory tokens
- segment anchors: compressed tokens over short contiguous spans
- global anchors: persistent summary tokens pooled from segment anchors
"""

from typing import Optional

import torch
import torch.nn as nn

from .prediction_memory import PredictionMemoryEncoder


class HierarchicalMemoryBank(nn.Module):
    """Three-level memory encoder for long-horizon rollout conditioning."""

    def __init__(
        self,
        *,
        dim: int,
        tail_tokens: int,
        segment_tokens: int,
        global_tokens: int,
        num_heads: int,
        init_scale: float = 0.02,
    ):
        super().__init__()

        self.tail_tokens = tail_tokens
        self.segment_tokens = segment_tokens
        self.global_tokens = global_tokens

        # Tail encoder is always present
        self.tail_encoder = PredictionMemoryEncoder(
            dim=dim,
            num_memory_tokens=tail_tokens,
            num_heads=num_heads,
        )
        self.tail_role = nn.Parameter(torch.randn(1, 1, dim) * init_scale)

        # Segment encoder: only if segment_tokens > 0
        if segment_tokens > 0:
            self.segment_encoder = PredictionMemoryEncoder(
                dim=dim,
                num_memory_tokens=segment_tokens,
                num_heads=num_heads,
            )
            self.segment_role = nn.Parameter(torch.randn(1, 1, dim) * init_scale)
        else:
            self.segment_encoder = None
            self.segment_role = None

        # Global pooling: only if global_tokens > 0 and segment_tokens > 0
        if global_tokens > 0 and segment_tokens > 0:
            self.global_queries = nn.Parameter(
                torch.randn(1, global_tokens, dim) * init_scale
            )
            self.global_pool = nn.MultiheadAttention(dim, num_heads, batch_first=True)
            self.global_role = nn.Parameter(torch.randn(1, 1, dim) * init_scale)
        else:
            self.global_queries = None
            self.global_pool = None
            self.global_role = None

    def add_tail_role(self, tokens: torch.Tensor) -> torch.Tensor:
        return tokens + self.tail_role

    def add_segment_role(self, tokens: torch.Tensor) -> torch.Tensor:
        return tokens + self.segment_role

    def pool_global_tokens(
        self,
        segment_tokens: torch.Tensor,
        segment_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Pool persistent global anchors from prefix segment anchors."""
        batch_size = segment_tokens.shape[0]
        queries = self.global_queries.expand(batch_size, -1, -1)
        key_padding_mask = None
        if segment_mask is not None:
            key_padding_mask = ~segment_mask
        pooled, _ = self.global_pool(
            queries,
            segment_tokens,
            segment_tokens,
            key_padding_mask=key_padding_mask,
        )
        return pooled + self.global_role
