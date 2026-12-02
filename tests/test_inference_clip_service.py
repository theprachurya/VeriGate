"""Unit tests for single-clip inference service (src/inference/clip_service.py)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import cv2
import numpy as np
import pytest
import torch

from src.inference.clip_service import (
    ClipPredictionService,
    InferenceInputError,
    compute_window_starts,
    sample_forensic_preview,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_PATH = PROJECT_ROOT / "artifacts/checkpoints/reliability_fusion/best_model.pt"


def test_service_initialization_missing_checkpoint() -> None:
    """Raises FileNotFoundError if checkpoint does not exist."""
    service = ClipPredictionService("nonexistent/checkpoint.pt")
    with pytest.raises(FileNotFoundError):
        service.load_model()


def test_service_status_fields() -> None:
    """Status dictionary contains all required health and configuration keys."""
    service = ClipPredictionService(CHECKPOINT_PATH)
    status = service.status()
    assert isinstance(status, dict)
    assert "ready" in status
    assert "checkpoint" in status
    assert "threshold_ready" in status
    assert "threshold_source" in status
    assert "device" in status
    assert "window_duration_s" in status
    assert "max_upload_mb" in status
    assert "max_clip_duration_s" in status
    assert status["checkpoint"] == "best_model.pt"


def test_service_load_model() -> None:
    """Model and checkpoint load cleanly, enabling ready status."""
    if not CHECKPOINT_PATH.is_file():
        pytest.skip(f"Checkpoint not available at {CHECKPOINT_PATH}")

    service = ClipPredictionService(CHECKPOINT_PATH)
    assert not service.status()["ready"]
    service.load_model()
    assert service.status()["ready"]
    assert service.model is not None


def test_input_validation_disallowed_extension() -> None:
    """Rejects files with disallowed extensions."""
    service = ClipPredictionService(CHECKPOINT_PATH)
    with tempfile.NamedTemporaryFile(suffix=".txt") as temp_file:
        with pytest.raises(InferenceInputError, match="Unsupported video format"):
            service.predict(temp_file.name)


def test_input_validation_nonexistent_file() -> None:
    """Rejects nonexistent files."""
    service = ClipPredictionService(CHECKPOINT_PATH)
    with pytest.raises(InferenceInputError, match="could not be found"):
        service.predict("nonexistent_video.mp4")


def test_threshold_cache_generation_and_load() -> None:
    """Validates threshold cache file format and loading."""
    if not CHECKPOINT_PATH.is_file():
        pytest.skip(f"Checkpoint not available at {CHECKPOINT_PATH}")

    service = ClipPredictionService(CHECKPOINT_PATH)
    service.load_model()
    val_manifest = service.manifest_dir / "val_manifest.csv"
    if val_manifest.is_file():
        cache_path = service._threshold_cache_path(val_manifest)
        if cache_path.is_file():
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            assert "threshold" in data
            assert "method" in data
            assert isinstance(data["threshold"], float)
            assert 0.0 <= data["threshold"] <= 1.0


def test_web_index_fixes_maxduration_and_has_custody_hooks() -> None:
    """Ensures web/index.html uses status.max_clip_duration_s cleanly without ReferenceError."""
    html = (PROJECT_ROOT / "web" / "index.html").read_text(encoding="utf-8")
    assert "maxDuration}" not in html
    assert "status.max_clip_duration_s" in html
    assert "clipShaDisplay" in html
    assert "timelineStrip" in html


def test_compute_window_starts_and_sample_preview() -> None:
    """Verifies sliding window schedule and labeled synthetic preview schema."""
    assert compute_window_starts(2.0, 2.0) == [0.0]
    starts = compute_window_starts(4.2, 2.0)
    assert starts[0] == 0.0
    assert len(starts) >= 3
    assert starts[-1] == pytest.approx(2.2, abs=0.01)

    preview = sample_forensic_preview()
    assert preview["is_synthetic_preview"] is True
    assert len(preview["timeline"]) >= 2
    assert preview["reliability"]["visual"] + preview["reliability"]["audio"] == pytest.approx(1.0)


def test_sliding_window_predict_with_fallback_threshold(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Runs multi-window predict end-to-end on a synthetic MP4 with a lightweight fake model."""
    clip_path = tmp_path / "sample_3s.mp4"
    writer = cv2.VideoWriter(str(clip_path), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (160, 160))
    for i in range(48):  # 3.2 seconds at 15 fps
        frame = np.full((160, 160, 3), 80 + (i % 40), dtype=np.uint8)
        writer.write(frame)
    writer.release()

    service = ClipPredictionService(CHECKPOINT_PATH, allow_default_threshold=True)

    class _DummyModel(torch.nn.Module):
        def forward(self, frames, mel_spec, quality_v, quality_a, visual_missing, audio_missing):
            bsz = frames.shape[0]
            return {
                "p_f": torch.full((bsz, 1), 0.72),
                "p_v": torch.full((bsz, 1), 0.78),
                "p_a": torch.full((bsz, 1), 0.35),
                "w_v": torch.full((bsz, 1), 0.80),
                "w_a": torch.full((bsz, 1), 0.20),
            }

    service.model = _DummyModel()
    service.checkpoint_sha256 = "dummyhash"

    # Inject minimal synthetic visual+audio feature extraction tensors cleanly
    def _fake_extract(_path: Path, start_s: float):
        return {
            "frames": torch.zeros((1, 16, 3, 160, 160), dtype=torch.float32),
            "mel_spec": torch.zeros((1, 1, 64, 200), dtype=torch.float32),
            "quality_v": torch.tensor([[0.9, 140.0, 4200.0, 120.0, 15.0, 0.4, 0.1]], dtype=torch.float32),
            "quality_a": torch.tensor([[0.6, 0.08, 0.0, 14.5, 0.0]], dtype=torch.float32),
            "visual_missing": torch.tensor([[0.0]], dtype=torch.float32),
            "audio_missing": torch.tensor([[0.0]], dtype=torch.float32),
            "quality_v_vec": [0.9, 140.0, 4200.0, 120.0, 15.0, 0.4, 0.1],
            "quality_a_vec": [0.6, 0.08, 0.0, 14.5, 0.0],
            "visual_missing_flag": False,
            "audio_missing_flag": False,
        }

    monkeypatch.setattr(service, "_extract_window_tensors", _fake_extract)
    result = service.predict(clip_path)

    assert result["is_synthetic_preview"] is False
    assert result["threshold"] == 0.5
    assert result["threshold_source"].startswith("fallback_default")
    assert result["prediction"] == "fake"
    assert len(result["timeline"]) >= 2
    assert len(result["clip_sha256"]) == 64
    assert result["quality"]["blur_variance"] == pytest.approx(140.0)
    assert result["quality"]["snr_proxy_db"] == pytest.approx(14.5)
    assert result["reliability"]["visual"] + result["reliability"]["audio"] == pytest.approx(1.0)
