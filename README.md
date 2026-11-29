# NeuroHorizon

**Long-Horizon Forecasting of Neural Population Activity with Hierarchical Memory**

Peng Jiang and Xiaoxuan Jia · NeurIPS 2026

[Paper](https://arxiv.org/abs/2611.10617) · [Code](https://github.com/Jp-17/NeuroHorizon)

## Installation

Tested on Linux with Python 3.10 and PyTorch 2.10. Install a driver-compatible PyTorch build first. Attention uses PyTorch SDPA by default.

```bash
git clone https://github.com/Jp-17/NeuroHorizon.git
cd NeuroHorizon
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Run commands from the repository root. Optional W&B logging requires `python -m pip install -e '.[logging]'` and is disabled by default.

## Repository layout

```text
configs/                 Dataset selections, model settings, and training presets
src/torch_brain/          NeuroHorizon and supporting neural/data modules
scripts/train.py         Training and best/last checkpoint export
scripts/eval_formal.py    TF and rollout evaluation
scripts/data/            Download and preprocessing commands
scripts/verify_data_splits.py
tests/                   Configuration, model, metrics, and data preparation checks
```

Data: `data/processed/<brainset>/<session>.h5`. Outputs: `outputs/<preset>/`. Both are Git-ignored.

## Data preparation

Preserve the supplied train/validation/test splits to avoid leakage between overlapping windows. Follow each dataset provider's terms.

### Perich–Miller and O'Doherty–Sabes

In the training environment:

```bash
python -m pip install -r requirements-data.txt
python scripts/data/prepare_brainsets.py --dataset pm --dry-run
python scripts/data/prepare_brainsets.py --dataset pm
python scripts/data/prepare_brainsets.py --dataset ods
```

Downloads the selected 10 Perich–Miller or 47 O'Doherty–Sabes sessions. Use `--dry-run` to preview, `--sessions <session_id> ...` for a subset, and `--raw-dir` / `--processed-dir` for storage paths.

Sources: [Perich–Miller / DANDI 000688](https://dandiarchive.org/dandiset/000688), [O'Doherty–Sabes / Zenodo](https://zenodo.org/records/3854034), and [brainsets](https://github.com/neuro-galaxy/brainsets).

### Allen natural-movie recordings

Use a **separate Python 3.10 environment** for AllenSDK's older NumPy dependencies:

```bash
python3.10 -m venv .venv-allen
source .venv-allen/bin/activate
python -m pip install -r requirements-allen.txt
python scripts/data/download_allen_nwb.py --dry-run
python scripts/data/download_allen_nwb.py --cache-dir data/raw/allen
python scripts/data/convert_nwb_to_movie_only.py --cache-dir data/raw/allen
deactivate
source .venv/bin/activate
```

Downloads the configured 32 sessions. Both scripts accept `--sessions <numeric_id> ...`. Conversion defaults to `data/processed/allen_visual_coding_neuropixels_movie_only/`, configurable with `--output-dir`. 

Source: [Allen Visual Coding Neuropixels](https://portal.brain-map.org/circuits-behavior/visual-coding-neuropixels).

## Training

All presets use 500 ms of observed history and 20 ms count bins.

| Preset (`--config-name`) | Dataset | Forecast |
|---|---|---:|
| `train_pm_100ms` | Perich–Miller, 10 sessions | 100 ms |
| `train_pm_240ms` | Perich–Miller, 10 sessions | 240 ms |
| `train_pm_500ms` | Perich–Miller, 10 sessions | 500 ms |
| `train_pm_1000ms` | Perich–Miller, 10 sessions | 1000 ms |
| `train_ods_500ms` | O'Doherty–Sabes, 47 sessions | 500 ms |
| `train_allen_500ms` | Allen Movie-Only, 32 sessions | 500 ms |

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/train.py --config-name train_pm_500ms

# Alternative dataset, seed, and storage:
CUDA_VISIBLE_DEVICES=0 python scripts/train.py --config-name train_ods_500ms \
  data_root=/path/to/processed log_dir=./outputs/ods_seed43 seed=43
```

Defaults: SparseLamb, cosine OneCycle, 300 epochs, bfloat16 mixed precision, seed 42. Scheduled sampling increases from 0 to 0.5 over 150 epochs.

## Evaluation

**Rollout** feeds predictions back after the initial history. **Teacher forcing** uses true preceding activity. Report them separately.

```bash
# Teacher-forced test evaluation:
CUDA_VISIBLE_DEVICES=0 python scripts/eval_formal.py \
  --log-dir outputs/pm_500ms --checkpoint-kind best --split test \
  --skip-trial --output outputs/pm_500ms/test_results_tf.json

# Autonomous rollout test evaluation:
CUDA_VISIBLE_DEVICES=0 python scripts/eval_formal.py \
  --log-dir outputs/pm_500ms --checkpoint-kind best --split test --rollout \
  --skip-trial --output outputs/pm_500ms/test_results_rollout.json
```

Options: `--checkpoint /path/to/model.ckpt`, `--data-root-override /path/to/processed`, and `--split valid`. Output filenames must end in `_tf.json` or `_rollout.json`.

All datasets support continuous-window evaluation. Remove `--skip-trial` for Perich–Miller trial-aligned/PSTH evaluation.

Output includes:

- `continuous.fp_bps`: global spike-weighted score.
- `continuous.per_session_fp_bps` / `continuous.session_summary`: session scores and mean ± SEM.
- `continuous.per_bin_fp_bps`: spike-weighted score per forecast bin.
- Count R² and checkpoint, split, and evaluation metadata.

## Citation

```bibtex
@article{jiang2026neurohorizon,
  title={NeuroHorizon: Long-Horizon Forecasting of Neural Population Activity with Hierarchical Memory},
  author={Jiang, Peng and Jia, Xiaoxuan},
  journal={arXiv preprint arXiv:2611.10617},
  year={2026}
}
```

## License and acknowledgments

Released under [Apache-2.0](LICENSE). Built on [POYO](https://github.com/nerdslab/poyo), [torch_brain / POYO+](https://github.com/neuro-galaxy/torch_brain), and [brainsets](https://github.com/neuro-galaxy/brainsets). Please cite the methods and datasets you use.
