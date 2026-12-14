# VeriGate

Audio-visual deepfake detection with per-window reliability gating. The model scores aligned face-motion and speech-spectrogram features, weights each modality per 2-second window (`w_v`, `w_a`), and flags low-quality inputs using blur and SNR diagnostics. The experimental protocol, input contracts, and evaluation rules are documented in [docs/PROJECT_BRIEF.md](docs/PROJECT_BRIEF.md).

No benchmark claims are made beyond artifacts produced under the documented splits.

## Architecture and pipeline

- **Visual branch**: OpenCV Haar face crops fed to a compact visual backbone (`torchvision` when available, with a local convolutional fallback when pretrained weights are disabled or offline). Landmark alignment and RetinaFace/MediaPipe are not implemented.
- **Audio branch**: `ffmpeg`/`ffprobe` extraction to mono waveforms and log-mel spectrograms.
- **Fusion**: Unimodal baselines, equal-weight/concatenation fusion, and learned reliability-gated fusion with post-hoc temperature scaling fit strictly on validation predictions.
- **Web review interface (`scripts/serve_web.py`)**: FastAPI/local UI on `127.0.0.1:7860` that runs sliding 2-second window inference, plots reliability weights and blur/SNR diagnostics along a seekable timeline, checks SHA-256 chain-of-custody hashes, and exports JSON/printable reports. Limits are configured in `configs/web_app_config.yaml`.

## Setup

Requires Python 3.10+, `ffmpeg`, and `ffprobe` on `PATH`.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Licensed datasets

Do not store dataset media inside tracked directories. Request access under each dataset's terms, download locally, and point the environment variables (or `configs/data_config.yaml`) at your local root:

```bash
export FAKEAVCELEB_ROOT="/path/to/FakeAVCeleb"   # Main paired AV benchmark
export DFDC_ROOT="/path/to/DFDC"                 # Visual-transfer experiments only (audio labels unverified)
```

On Windows PowerShell:

```powershell
$env:FAKEAVCELEB_ROOT = 'D:\licensed-data\FakeAVCeleb'
$env:DFDC_ROOT = 'D:\licensed-data\DFDC'
```

- **FakeAVCeleb**: Request access via the [official dataset page](https://sites.google.com/view/fakeavcelebdash-lab/download).
- **DFDC**: Follow Meta's [official access instructions](https://ai.meta.com/datasets/dfdc/) (requires an AWS account and IAM credentials).
- **MLAAD-tiny (optional audio-only transfer probe)**: Downloads the pinned German slice to ignored `data/raw/`. Spoof audio is CC BY-NC 4.0 and bona-fide M-AILABS audio retains its original license. Because FakeAVCeleb trains its audio head against clip-level `clip_fake` while MLAAD-tiny labels bona-fide vs. spoof, keep these evaluations separate from paired AV results:

  ```bash
  python -m pip install -r requirements-data.txt
  python scripts/download_mlaad_tiny.py
  ```

See [docs/DATASETS.md](docs/DATASETS.md) for storage planning, label semantics, and candidate alternatives.

## Usage

### 1. Data audit and manifests

Build `manifests/source_table.csv`, identity-disjoint train/val/test splits, and `manifests/data_audit_report.json`:

```bash
python scripts/run_data_audit.py --config configs/data_config.yaml
```

For an exploratory cross-manipulation run holding out the configured `faceswap` family (27 train / 4 val / 5 seen-test identities; 464 held-out identities):

```bash
python scripts/build_cross_manip_split.py
python -m src.train.train_reliability_fusion --manifest-dir manifests/splits/cross_manipulation_faceswap
python scripts/run_full_evaluation.py --manifest-dir manifests/splits/cross_manipulation_faceswap --checkpoint <checkpoint-path>
```

### 2. Training

First epoch extracts and caches features under gitignored `data/cache/features/`. Checkpoints and resolved YAML configs are saved to `artifacts/checkpoints/`.

```bash
python -m src.train.train_unimodal --modality visual
python -m src.train.train_unimodal --modality audio
python -m src.train.train_fixed_fusion --mode equal_weight
python -m src.train.train_reliability_fusion
```

Pass `--epochs 1 --seed 42` for a quick smoke training pass.

### 3. Evaluation

Fits decision thresholds and temperature on validation predictions and evaluates the locked test split once, saving raw and calibrated metrics to `reports/evaluation/evaluation_results.json`:

```bash
python scripts/run_full_evaluation.py --checkpoint artifacts/checkpoints/reliability_fusion/best_model.pt
```

Optional MLAAD-tiny audio-only evaluation (reuses the FakeAVCeleb validation threshold without retuning on MLAAD-tiny; use `--limit-groups 16` only for smoke runs):

```bash
python scripts/run_mlaad_audio_eval.py --checkpoint artifacts/checkpoints/unimodal_audio/best_model.pt
```

### 4. Local forensic web UI

```bash
python scripts/serve_web.py --checkpoint artifacts/checkpoints/reliability_fusion/best_model.pt
# Fallback nominal 0.5 threshold when FakeAVCeleb validation data is not mounted:
python scripts/serve_web.py --checkpoint artifacts/checkpoints/reliability_fusion/best_model.pt --allow-default-threshold
```

## Tests

```bash
python -m pytest tests -q
python scripts/run_data_audit.py --fixture-only --output-dir reports/fixture-audit
```

The fixture audit exercises decode and feature extraction contracts using synthetic clips in `tests/fixtures/` without generating dataset manifests or training models.

## Repository layout

- [AGENTS.md](AGENTS.md) — module boundaries and build constraints
- [docs/PROJECT_BRIEF.md](docs/PROJECT_BRIEF.md) — canonical protocol and hypotheses
- [docs/DATASETS.md](docs/DATASETS.md) — dataset access and disk budget notes
- `configs/*.yaml` — data, model, training, evaluation, and web app configuration
