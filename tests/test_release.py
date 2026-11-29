import json
from pathlib import Path

import hydra
import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir

from conftest import ROOT, load_script


@pytest.mark.parametrize("name,horizon,sessions", [
    ("pm_100ms", 0.1, 10), ("pm_240ms", 0.24, 10),
    ("pm_500ms", 0.5, 10), ("pm_1000ms", 1.0, 10),
    ("ods_500ms", 0.5, 47), ("allen_500ms", 0.5, 32),
])
def test_public_configs(name, horizon, sessions):
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        cfg = compose(config_name=f"train_{name}")
    assert cfg.model.pred_window == horizon
    assert cfg.model.sequence_length - horizon == pytest.approx(0.5)
    assert len(cfg.dataset[0].selection[0].sessions) == sessions
    assert cfg.model.prediction_memory_block_dropout == 0.15
    assert cfg.model.use_session_embedding
    assert cfg.epochs == 300
    assert not Path(cfg.data_root).is_absolute()
    assert not Path(cfg.log_dir).is_absolute()
    model = hydra.utils.instantiate(cfg.model)
    assert model.T_pred_bins == round(horizon / 0.02)
    if horizon == 0.24:
        assert cfg.sampling_window_s == 0.75
        assert model.sequence_length == 0.74


def test_tokenize_forward_backward_rollout_and_reload(tiny_model, synthetic_sample, tmp_path):
    from torch_brain.data import collate
    from torch_brain.nn.loss import PoissonNLLLoss

    batch = collate([tiny_model.tokenize(synthetic_sample)])
    target = batch["target_spike_counts"]
    assert target.shape == (1, 4, 2)
    assert target.sum() == 4
    inputs = batch["model_inputs"]
    tiny_model.train()
    output = tiny_model(**inputs, target_counts=target)
    loss = PoissonNLLLoss()(output, target)
    loss.backward()
    assert torch.isfinite(loss)
    assert any(p.grad is not None for p in tiny_model.parameters())
    tiny_model.eval()
    with torch.no_grad():
        tf = tiny_model(**inputs, target_counts=target)
        ro = tiny_model.generate(**inputs)
        altered = tiny_model(**inputs, target_counts=target + 5)
    assert torch.isfinite(tf).all() and torch.isfinite(ro).all()
    assert ro.shape == tf.shape == target.shape
    # No future count is available for the first prediction step.
    torch.testing.assert_close(tf[:, :1], altered[:, :1])
    assert not torch.equal(tf[:, 1:], altered[:, 1:])
    path = tmp_path / "model.pt"
    torch.save(tiny_model.state_dict(), path)
    tiny_model.load_state_dict(torch.load(path, weights_only=False))
    with torch.no_grad():
        torch.testing.assert_close(ro, tiny_model.generate(**inputs), rtol=0, atol=0)


def test_metrics_use_spike_weighted_sums():
    from torch_brain.utils.neurohorizon_metrics import fp_bps_stats, finalize_fp_bps_from_stats

    target = torch.tensor([[[1., 3.], [2., 1.]]])
    prediction = torch.log(torch.tensor([[[1.2, 2.], [1., 1.5]]]))
    null = torch.log(torch.tensor([[1., 2.]]))
    mask = torch.ones(1, 2, dtype=torch.bool)
    stats = fp_bps_stats(prediction, target, null, mask)
    actual = finalize_fp_bps_from_stats(*stats)
    expected = ((target * prediction - prediction.exp()) -
                (target * null.unsqueeze(1) - null.unsqueeze(1).exp())).sum() / (target.sum() * np.log(2))
    torch.testing.assert_close(actual, expected.to(actual.dtype))


def test_checkpoint_relocation_prefers_local_alias(tmp_path):
    module = load_script("eval_formal")
    checkpoint_dir = tmp_path / "lightning_logs/version_0/checkpoints"
    checkpoint_dir.mkdir(parents=True)
    best = checkpoint_dir / "best.ckpt"
    best.touch()
    (checkpoint_dir / "checkpoint_summary.json").write_text(
        json.dumps({"best_alias_path": "/old/machine/best.ckpt"}))
    assert module.find_checkpoint(str(tmp_path), "best") == str(best)


def test_importing_training_does_not_patch_torch_load():
    original = torch.load
    load_script("train")
    assert torch.load is original


def test_dataset_selection_rejects_unknown_sessions():
    from prepare_brainsets import select_sessions

    path = ROOT / "configs/dataset/perich_miller_10sessions.yaml"
    sessions = select_sessions(path, "perich_miller_population_2018")
    assert len(sessions) == 10
    with pytest.raises(ValueError, match="outside"):
        select_sessions(path, "perich_miller_population_2018", ["missing"])


def test_allen_split_assignments():
    module = load_script("data/convert_nwb_to_movie_only")
    starts = np.arange(900 * 20, dtype=float) / 30
    epochs = module.get_movie_epoch_intervals(starts, starts + 1/30, 900)
    assert len(epochs) == 20
    assignments = [module.M1_TRAIN_EPOCHS, module.M1_VALID_EPOCHS, module.M1_TEST_EPOCHS]
    assert [len(v) for v in assignments] == [14, 2, 4]
    assert sorted(sum(assignments, [])) == list(range(20))
    assert [len(module.M3_TRAIN_EPOCHS), len(module.M3_VALID_EPOCHS), len(module.M3_TEST_EPOCHS)] == [7, 2, 1]


@pytest.mark.parametrize("brainset", ["odoherty_sabes_nonhuman_2017", "allen_visual_coding_neuropixels_movie_only"])
def test_continuous_dataset_audit_without_trials(tmp_path, brainset):
    import h5py

    module = load_script("verify_data_splits")
    path = tmp_path / "s0.h5"
    with h5py.File(path, "w") as h:
        h.create_group("brainset").attrs["id"] = brainset
        h.create_group("session").attrs.update(id="s0", task="continuous", recording_date="2026-01-01")
        h.create_group("subject").attrs["id"] = "subject0"
        h.create_group("units").create_dataset("id", data=np.array([b"u0"]))
        spikes = h.create_group("spikes")
        spikes.create_dataset("timestamps", data=np.array([0.2, 1.2, 2.2]))
        spikes.create_dataset("unit_index", data=np.zeros(3, dtype=int))
        for i, split in enumerate(["train", "valid", "test"]):
            group = h.create_group(f"{split}_domain")
            group.attrs.update(object="Interval", allow_split_mask_overlap=False)
            group.create_dataset("start", data=[float(i)])
            group.create_dataset("end", data=[float(i + 1)])
    result = module.audit_file(path, brainset, "s0")
    assert result["split_interval_counts"] == {"train": 1, "valid": 1, "test": 1}
    with h5py.File(path, "r+") as h:
        h["test_domain/start"][0] = 1.5
    with pytest.raises(ValueError, match="overlap"):
        module.audit_file(path, brainset, "s0")


def test_allen_downloader_keeps_sdk_metadata(tmp_path, monkeypatch):
    import sys
    import types
    import pandas as pd

    module = load_script("data/download_allen_nwb")
    sid = 715093703
    cached_nwb = tmp_path / f"session_{sid}/session_{sid}.nwb"
    cached_nwb.parent.mkdir()
    cached_nwb.write_bytes(b"already downloaded")
    raw = pd.DataFrame({"specimen_id": [699733581], "date_of_acquisition": ["2019-01-19"],
                        "genotype": ["original-genotype"]}, index=[sid])

    class FakeCache:
        @classmethod
        def from_warehouse(cls, manifest):
            assert Path(manifest).parent == tmp_path
            return cls()

        def get_session_table(self, suppress=None):
            assert suppress == []
            raw.to_csv(tmp_path / "sessions.csv", index_label="id")
            return raw.rename(columns={"genotype": "full_genotype"})

        def get_session_data(self, session):
            raise AssertionError("An existing NWB file must not be downloaded again")

    name = "allensdk.brain_observatory.ecephys.ecephys_project_cache"
    fake = types.ModuleType(name)
    fake.EcephysProjectCache = FakeCache
    monkeypatch.setitem(sys.modules, name, fake)
    monkeypatch.setattr(sys, "argv", ["download_allen_nwb.py", "--cache-dir", str(tmp_path),
                                      "--sessions", str(sid)])
    module.main()
    metadata = pd.read_csv(tmp_path / "sessions.csv")
    assert metadata.loc[0, "genotype"] == "original-genotype"
    assert metadata.loc[0, "date_of_acquisition"] == "2019-01-19"
    assert "full_genotype" not in metadata.columns
