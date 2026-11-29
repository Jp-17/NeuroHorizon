import importlib.util
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/data"))
torch.set_num_threads(2)


def load_script(name):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"nh_test_{name.replace('/', '_')}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def tiny_model():
    from torch_brain.models import NeuroHorizon

    torch.manual_seed(42)
    model = NeuroHorizon(
        sequence_length=0.58, pred_window=0.08, bin_size=0.02,
        latent_step=0.1, num_latents_per_step=1, dim=16,
        enc_depth=1, dec_depth=1, dim_head=8, cross_heads=1, self_heads=1,
        ffn_dropout=0.0, lin_dropout=0.0, atn_dropout=0.0, max_pred_bins=50,
        feedback_method="none", decoder_variant="local_prediction_memory",
        memory_mode="hierarchical", prediction_memory_k=1, prediction_memory_heads=1,
        hierarchical_tail_bins=2, hierarchical_segment_stride=2,
        hierarchical_num_global_anchors=0, hierarchical_segment_tokens=1,
        hierarchical_use_segment=True, prediction_memory_input_dropout=0.0,
        prediction_memory_input_noise_std=0.0, prediction_memory_block_dropout=0.0,
        decoder_train_mode="scheduled_sampling", decoder_rollout_prob=0.0,
    )
    model.unit_emb.initialize_vocab(["u0", "u1"])
    model.session_emb.initialize_vocab(["synthetic/s0"])
    return model


@pytest.fixture
def synthetic_sample():
    import numpy as np
    from temporaldata import ArrayDict, Data, Interval, IrregularTimeSeries

    return Data(
        brainset=Data(id="synthetic"), session=Data(id="s0"),
        units=ArrayDict(id=np.array(["u0", "u1"])),
        spikes=IrregularTimeSeries(
            timestamps=np.array([0.01, 0.04, 0.17, 0.31, 0.51, 0.515, 0.535, 0.555]),
            unit_index=np.array([0, 1, 0, 1, 0, 1, 0, 1]),
            domain=Interval(0.0, 0.58),
        ),
        domain=Interval(0.0, 0.58),
    )
