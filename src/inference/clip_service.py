"""Run one uploaded clip through the configured detector without retaining media."""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from src.data.manifest_dataset import ManifestAVDataset, dataset_roots_from_config
from src.decode.audio_decoder import decode_audio_window
from src.decode.video_decoder import decode_video_window
from src.evaluate.metrics import find_optimal_threshold
from src.models.full_model import FullModel
from src.preprocess.audio_features import compute_log_mel_spectrogram
from src.preprocess.face_extraction import FaceExtractor
from src.preprocess.quality_features import compute_audio_quality, compute_visual_quality
from src.utils.config_loader import (
    load_data_config,
    load_eval_config,
    load_model_config,
    load_train_config,
    load_yaml,
)
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class InferenceInputError(ValueError):
    """An uploaded clip cannot be used under the configured demo input contract."""


def _sha256_file(path: Path) -> str:
    """Hash a local file in bounded memory chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_bytes(value: bytes) -> str:
    """Return a SHA-256 digest for a small configuration or manifest file."""
    return hashlib.sha256(value).hexdigest()


def _project_path(path: str | Path) -> Path:
    """Resolve relative paths from the repository root rather than the shell cwd."""
    resolved = Path(path).expanduser()
    return resolved.resolve() if resolved.is_absolute() else (PROJECT_ROOT / resolved).resolve()


def compute_window_starts(duration_s: float, window_duration_s: float, max_windows: int = 7) -> list[float]:
    """Compute sliding 1.0s-step window start timestamps covering a clip cleanly."""
    if duration_s <= window_duration_s + 1e-4:
        return [0.0]
    starts: list[float] = []
    step_s = max(1.0, window_duration_s * 0.5)
    t = 0.0
    while t + window_duration_s <= duration_s + 1e-4 and len(starts) < max_windows - 1:
        starts.append(round(t, 3))
        t += step_s
    tail_start = round(max(0.0, duration_s - window_duration_s), 3)
    if not starts or abs(starts[-1] - tail_start) > 0.05:
        starts.append(tail_start)
    return starts[:max_windows]


def sample_forensic_preview() -> dict[str, Any]:
    """Return an explicitly labeled synthetic UI preview matching VeriGate's inference schema."""
    return {
        "is_synthetic_preview": True,
        "prediction": "fake",
        "p_fake": 0.742,
        "threshold": 0.500,
        "threshold_source": "synthetic_ui_preview (illustrative sample only — not a benchmark)",
        "threshold_method": "illustrative_preview",
        "scores": {"fused": 0.742, "visual": 0.818, "audio": 0.412},
        "reliability": {"visual": 0.81, "audio": 0.19},
        "quality": {
            "face_detection_rate": 0.94,
            "blur_variance": 182.4,
            "luminance_mean": 118.2,
            "voice_activity_fraction": 0.31,
            "snr_proxy_db": 7.4,
            "clipped_sample_ratio": 0.0,
            "visual_missing": False,
            "audio_missing": False,
        },
        "timeline": [
            {
                "window_idx": 0,
                "start_s": 0.0,
                "end_s": 2.0,
                "p_fake": 0.48,
                "p_visual": 0.51,
                "p_audio": 0.39,
                "w_visual": 0.72,
                "w_audio": 0.28,
                "face_detection_rate": 1.0,
                "voice_activity_fraction": 0.55,
                "visual_missing": False,
                "audio_missing": False,
            },
            {
                "window_idx": 1,
                "start_s": 1.0,
                "end_s": 3.0,
                "p_fake": 0.78,
                "p_visual": 0.86,
                "p_audio": 0.44,
                "w_visual": 0.82,
                "w_audio": 0.18,
                "face_detection_rate": 0.94,
                "voice_activity_fraction": 0.29,
                "visual_missing": False,
                "audio_missing": False,
            },
            {
                "window_idx": 2,
                "start_s": 2.0,
                "end_s": 4.0,
                "p_fake": 0.89,
                "p_visual": 0.94,
                "p_audio": 0.41,
                "w_visual": 0.86,
                "w_audio": 0.14,
                "face_detection_rate": 0.94,
                "voice_activity_fraction": 0.22,
                "visual_missing": False,
                "audio_missing": False,
            },
        ],
        "window_duration_s": 2.0,
        "video": {"duration_s": 4.0, "width": 1280, "height": 720},
        "checkpoint": "synthetic-ui-preview",
        "checkpoint_sha256": None,
        "clip_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    }


class ClipPredictionService:
    """Load one full AV checkpoint, select its operating point on validation, and score uploads."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        data_config_path: str | Path = "configs/data_config.yaml",
        model_config_path: str | Path = "configs/model_config.yaml",
        train_config_path: str | Path = "configs/train_config.yaml",
        eval_config_path: str | Path = "configs/eval_config.yaml",
        manifest_dir: str | Path = "manifests/splits",
        web_config_path: str | Path = "configs/web_app_config.yaml",
        allow_default_threshold: bool = False,
    ) -> None:
        """Initialize config and paths; model and validation threshold load lazily."""
        self.checkpoint_path = _project_path(checkpoint_path)
        self.data_config_path = _project_path(data_config_path)
        self.model_config_path = _project_path(model_config_path)
        self.train_config_path = _project_path(train_config_path)
        self.eval_config_path = _project_path(eval_config_path)
        self.manifest_dir = _project_path(manifest_dir)
        self.web_config_path = _project_path(web_config_path)
        self.allow_default_threshold = bool(allow_default_threshold)

        self.data_config = load_data_config(config_path=self.data_config_path)
        self.model_config = load_model_config(config_path=self.model_config_path)
        self.train_config = load_train_config(config_path=self.train_config_path)
        self.eval_config = load_eval_config(config_path=self.eval_config_path)
        self.web_config = load_yaml(self.web_config_path).get("server", {})
        self.max_upload_bytes = int(self.web_config["max_upload_mb"]) * 1024 * 1024
        self.max_clip_duration_s = float(self.web_config["max_clip_duration_s"])
        self.max_frame_pixels = int(self.web_config["max_frame_pixels"])
        self.allowed_extensions = {
            str(suffix).lower()
            for suffix in self.web_config["allowed_extensions"]
        }
        self.threshold_cache_dir = _project_path(self.web_config["threshold_cache_dir"])

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: Any = None
        self.checkpoint_sha256: str | None = None
        self.threshold: float | None = None
        self.threshold_source: str = "FakeAVCeleb validation"
        self._lock = threading.RLock()

    @property
    def window_duration_s(self) -> float:
        """Return the configured inference window duration."""
        return float(self.data_config.decode.window_duration_s)

    def load_model(self) -> None:
        """Load a full audio-visual checkpoint and reject audio-only baselines."""
        with self._lock:
            if self.model is not None:
                return
            if not self.checkpoint_path.is_file():
                raise FileNotFoundError(f"Checkpoint does not exist: {self.checkpoint_path}")

            checkpoint = torch.load(
                self.checkpoint_path, map_location=self.device, weights_only=False
            )
            state = checkpoint.get("model_state_dict", checkpoint)
            if not any(key.startswith("audio_encoder.") for key in state):
                raise ValueError(
                    "The browser demo needs a full audio-visual checkpoint. "
                    "Choose artifacts/checkpoints/reliability_fusion/best_model.pt."
                )

            # All visual encoder weights are in the checkpoint; avoid downloading
            # ImageNet weights just to overwrite them during state restoration.
            self.model_config.visual_encoder.pretrained = False
            model = FullModel(self.model_config)
            model.load_state_dict(state, strict=True)
            model.to(self.device).eval()
            self.model = model
            self.checkpoint_sha256 = _sha256_file(self.checkpoint_path)
            logger.info("Loaded local AV checkpoint %s on %s", self.checkpoint_path.name, self.device)

    def status(self) -> dict[str, Any]:
        """Describe local readiness without loading or evaluating any dataset rows."""
        validation_manifest = self.manifest_dir / "val_manifest.csv"
        threshold_cached = False
        if self.threshold is not None:
            threshold_cached = True
        elif self.checkpoint_sha256 is not None and validation_manifest.is_file():
            threshold_cached = self._threshold_cache_path(validation_manifest).is_file()
        return {
            "ready": self.model is not None,
            "checkpoint": self.checkpoint_path.name,
            "threshold_ready": threshold_cached,
            "threshold_source": self.threshold_source,
            "device": str(self.device),
            "window_duration_s": self.window_duration_s,
            "max_upload_mb": self.max_upload_bytes // (1024 * 1024),
            "max_clip_duration_s": self.max_clip_duration_s,
        }

    def _threshold_cache_path(self, validation_manifest: Path) -> Path:
        """Return the ignored local cache path for this checkpoint and validation manifest."""
        assert self.checkpoint_sha256 is not None
        key = _sha256_bytes(
            "|".join(
                (
                    self.checkpoint_sha256,
                    _sha256_file(validation_manifest),
                    _sha256_file(self.data_config_path),
                    _sha256_file(self.model_config_path),
                    _sha256_file(self.eval_config_path),
                    str(self.eval_config.threshold.get("method", "youden_j")),
                )
            ).encode("utf-8")
        )[:20]
        self.threshold_cache_dir.mkdir(parents=True, exist_ok=True)
        return self.threshold_cache_dir / f"validation_threshold_{key}.json"

    def _fit_validation_threshold(self) -> float:
        """Choose the app's decision threshold using only the configured validation manifest."""
        if self.model is None:
            raise RuntimeError("Load the model before fitting its validation threshold")
        validation_manifest = self.manifest_dir / "val_manifest.csv"
        if not validation_manifest.is_file():
            if self.allow_default_threshold:
                self.threshold = 0.5
                self.threshold_source = "fallback_default (validation manifest unavailable)"
                return self.threshold
            raise FileNotFoundError(
                f"Validation manifest not found: {validation_manifest}. Build the data manifests first."
            )
        cache_path = self._threshold_cache_path(validation_manifest)
        if cache_path.is_file():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            self.threshold = float(cached["threshold"])
            self.threshold_source = str(cached.get("source", "FakeAVCeleb validation"))
            return self.threshold

        roots = dataset_roots_from_config(self.data_config)
        if "fakeavceleb" not in roots:
            if self.allow_default_threshold:
                self.threshold = 0.5
                self.threshold_source = "fallback_default (FakeAVCeleb root unmounted)"
                return self.threshold
            raise RuntimeError(
                "The app needs the local FakeAVCeleb validation data to choose its operating threshold. "
                "Set FAKEAVCELEB_ROOT or datasets.fakeavceleb.root."
            )
        validation_data = ManifestAVDataset(
            validation_manifest,
            roots,
            _project_path(self.data_config.cache.cache_dir) / "features",
            self.data_config,
            allowed_datasets={"fakeavceleb"},
        )
        batch_size = max(1, int(self.train_config.batch_size))
        loader = DataLoader(validation_data, batch_size=batch_size, shuffle=False, num_workers=0)

        logits: list[torch.Tensor] = []
        targets: list[torch.Tensor] = []
        self.model.eval()
        with torch.inference_mode():
            for batch in loader:
                output = self.model(
                    frames=batch["frames"].to(self.device, dtype=torch.float32),
                    mel_spec=batch["mel_spec"].to(self.device, dtype=torch.float32),
                    quality_v=batch["quality_v"].to(self.device, dtype=torch.float32),
                    quality_a=batch["quality_a"].to(self.device, dtype=torch.float32),
                    visual_missing=batch["visual_missing"].to(self.device, dtype=torch.float32),
                    audio_missing=batch["audio_missing"].to(self.device, dtype=torch.float32),
                )
                logits.append(output["logit_f"].float().cpu().reshape(-1))
                targets.append(batch["target"].float().cpu().reshape(-1))
        if not targets:
            raise ValueError("FakeAVCeleb validation manifest produced no usable clips")
        y = torch.cat(targets).numpy()
        probabilities = torch.sigmoid(torch.cat(logits)).numpy()
        method = str(self.eval_config.threshold.get("method", "youden_j"))
        self.threshold = find_optimal_threshold(y, probabilities, method=method)
        self.threshold_source = "FakeAVCeleb validation"
        cache_path.write_text(
            json.dumps(
                {
                    "threshold": self.threshold,
                    "method": method,
                    "source": self.threshold_source,
                    "checkpoint_sha256": self.checkpoint_sha256,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        logger.info("Fit demo threshold %.6f on FakeAVCeleb validation", self.threshold)
        return self.threshold

    def _inspect_video(self, path: Path) -> dict[str, float | int]:
        """Check basic container metadata against the configured short-clip limit."""
        capture = cv2.VideoCapture(str(path))
        try:
            if not capture.isOpened():
                raise InferenceInputError("Could not open this video. Try an H.264 MP4 clip.")
            fps = float(capture.get(cv2.CAP_PROP_FPS))
            frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        finally:
            capture.release()

        if fps <= 0 or frames <= 0 or width <= 0 or height <= 0:
            raise InferenceInputError("The video has invalid frame-rate or size metadata.")
        duration = frames / fps
        if duration < self.window_duration_s:
            raise InferenceInputError(
                f"The clip must be at least {self.window_duration_s:g} seconds long."
            )
        if duration > self.max_clip_duration_s:
            raise InferenceInputError(
                f"The clip is {duration:.1f} seconds long; the local demo limit is "
                f"{self.max_clip_duration_s:g} seconds. Trim it and try again."
            )
        if width * height > self.max_frame_pixels:
            raise InferenceInputError(
                f"The video resolution is {width}×{height}; the local demo accepts up to "
                f"{self.max_frame_pixels:,} pixels per frame."
            )
        return {"duration_s": duration, "width": width, "height": height}

    def _extract_window_tensors(self, path: Path, start_s: float) -> dict[str, Any]:
        """Decode one aligned 2s audio-visual window at start_s and build model tensors."""
        cfg = self.data_config
        norm = cfg.visual_normalization
        vis_mean = np.asarray(norm.mean, dtype=np.float32).reshape(1, 1, 1, 3)
        vis_std = np.asarray(norm.std, dtype=np.float32).reshape(1, 1, 1, 3)

        try:
            video = decode_video_window(
                path,
                start_s=start_s,
                window_duration_s=cfg.decode.window_duration_s,
                frames_per_window=cfg.decode.frames_per_window,
                target_fps=cfg.decode.target_fps,
            )
            face_extractor = FaceExtractor(
                box_expansion=cfg.face.box_expansion,
                crop_size=cfg.face.crop_size,
                detector=cfg.face.detector,
            )
            faces = face_extractor.extract_window_faces(
                video.frames, min_valid_frames=cfg.face.min_valid_frames
            )
            black_crop = np.zeros((cfg.face.crop_size, cfg.face.crop_size, 3), dtype=np.uint8)
            crops = np.stack([crop if crop is not None else black_crop for crop in faces.crops])
            quality_v = compute_visual_quality(
                faces.crops,
                face_areas=faces.face_areas,
                detection_confidences=faces.detection_confidences,
            ).to_vector()
            visual_missing = float(not faces.is_valid)
        except Exception as exc:
            logger.warning("Visual extraction failed at start_s=%.2f for %s: %s", start_s, path.name, exc)
            crops = np.zeros(
                (cfg.decode.frames_per_window, cfg.face.crop_size, cfg.face.crop_size, 3),
                dtype=np.uint8,
            )
            quality_v = np.zeros(cfg.quality_features.visual_dim, dtype=np.float32)
            visual_missing = 1.0

        try:
            audio = decode_audio_window(
                path,
                start_s=start_s,
                window_duration_s=cfg.decode.window_duration_s,
                target_sr=cfg.audio.sample_rate,
                peak_normalize=False,
            )
            quality_a = compute_audio_quality(
                audio.waveform,
                sample_rate=cfg.audio.sample_rate,
                expected_duration_s=cfg.decode.window_duration_s,
            ).to_vector()
            quality_a[2] = audio.clipped_sample_ratio
            waveform = audio.waveform
            if cfg.audio.peak_normalize and audio.peak_amplitude > 0:
                waveform = waveform / audio.peak_amplitude
            mel = compute_log_mel_spectrogram(
                waveform,
                sample_rate=cfg.audio.sample_rate,
                n_mels=cfg.mel.n_mels,
                window_length_ms=cfg.mel.window_length_ms,
                hop_length_ms=cfg.mel.hop_length_ms,
                f_min=cfg.mel.f_min,
                f_max=cfg.mel.f_max,
            )
            audio_missing = float(quality_a[0] < cfg.validity.min_vad_fraction)
            mel_spec = mel.spectrogram
        except Exception as exc:
            logger.warning("Audio extraction failed at start_s=%.2f for %s: %s", start_s, path.name, exc)
            expected_samples = int(cfg.audio.sample_rate * cfg.decode.window_duration_s)
            mel = compute_log_mel_spectrogram(
                np.zeros(expected_samples, dtype=np.float32),
                sample_rate=cfg.audio.sample_rate,
                n_mels=cfg.mel.n_mels,
                window_length_ms=cfg.mel.window_length_ms,
                hop_length_ms=cfg.mel.hop_length_ms,
                f_min=cfg.mel.f_min,
                f_max=cfg.mel.f_max,
            )
            mel_spec = mel.spectrogram
            quality_a = np.zeros(cfg.quality_features.audio_dim, dtype=np.float32)
            audio_missing = 1.0

        frames_f32 = ((crops.astype(np.float32) / 255.0) - vis_mean) / vis_std
        if visual_missing >= 0.5:
            frames_f32 = np.zeros_like(frames_f32)
        if audio_missing >= 0.5:
            mel_spec = np.zeros_like(mel_spec)

        return {
            "frames": torch.from_numpy(np.ascontiguousarray(frames_f32, dtype=np.float32)).permute(0, 3, 1, 2).unsqueeze(0),
            "mel_spec": torch.from_numpy(np.ascontiguousarray(mel_spec, dtype=np.float32)).unsqueeze(0).unsqueeze(0),
            "quality_v": torch.from_numpy(np.asarray(quality_v, dtype=np.float32)).unsqueeze(0),
            "quality_a": torch.from_numpy(np.asarray(quality_a, dtype=np.float32)).unsqueeze(0),
            "visual_missing": torch.tensor([[visual_missing]], dtype=torch.float32),
            "audio_missing": torch.tensor([[audio_missing]], dtype=torch.float32),
            "quality_v_vec": quality_v.tolist(),
            "quality_a_vec": quality_a.tolist(),
            "visual_missing_flag": bool(visual_missing >= 0.5),
            "audio_missing_flag": bool(audio_missing >= 0.5),
        }

    def predict(self, video_path: str | Path) -> dict[str, Any]:
        """Preprocess sliding windows across one local video, run detector, and return forensic readout."""
        path = Path(video_path).resolve()
        if path.suffix.lower() not in self.allowed_extensions:
            raise InferenceInputError(
                "Unsupported video format. Use MP4, MOV, MKV, AVI, or WebM."
            )
        if not path.is_file():
            raise InferenceInputError("The uploaded video could not be found.")
        if path.stat().st_size > self.max_upload_bytes:
            raise InferenceInputError(
                f"The file exceeds the {self.max_upload_bytes // (1024 * 1024)} MB upload limit."
            )
        video_info = self._inspect_video(path)
        clip_sha256 = _sha256_file(path)

        with self._lock:
            self.load_model()
            threshold = self.threshold if self.threshold is not None else self._fit_validation_threshold()
            assert self.model is not None

            window_starts = compute_window_starts(
                float(video_info["duration_s"]), self.window_duration_s
            )
            timeline: list[dict[str, Any]] = []

            for w_idx, start_s in enumerate(window_starts):
                tensors = self._extract_window_tensors(path, start_s)
                vm = tensors["visual_missing_flag"]
                am = tensors["audio_missing_flag"]
                if vm and am:
                    continue

                with torch.inference_mode():
                    output = self.model(
                        frames=tensors["frames"].to(self.device, dtype=torch.float32),
                        mel_spec=tensors["mel_spec"].to(self.device, dtype=torch.float32),
                        quality_v=tensors["quality_v"].to(self.device, dtype=torch.float32),
                        quality_a=tensors["quality_a"].to(self.device, dtype=torch.float32),
                        visual_missing=tensors["visual_missing"].to(self.device, dtype=torch.float32),
                        audio_missing=tensors["audio_missing"].to(self.device, dtype=torch.float32),
                    )

                qv = tensors["quality_v_vec"]
                qa = tensors["quality_a_vec"]
                timeline.append(
                    {
                        "window_idx": w_idx,
                        "start_s": round(start_s, 2),
                        "end_s": round(start_s + self.window_duration_s, 2),
                        "p_fake": float(output["p_f"].reshape(-1)[0].cpu().item()),
                        "p_visual": float(output["p_v"].reshape(-1)[0].cpu().item()),
                        "p_audio": float(output["p_a"].reshape(-1)[0].cpu().item()),
                        "w_visual": float(output["w_v"].reshape(-1)[0].cpu().item()),
                        "w_audio": float(output["w_a"].reshape(-1)[0].cpu().item()),
                        "face_detection_rate": float(qv[0]),
                        "blur_variance": float(qv[1]),
                        "luminance_mean": float(qv[3]),
                        "voice_activity_fraction": float(qa[0]),
                        "clipped_sample_ratio": float(qa[2]),
                        "snr_proxy_db": float(qa[3]),
                        "visual_missing": vm,
                        "audio_missing": am,
                    }
                )

            if not timeline:
                raise InferenceInputError(
                    f"No usable face or speech was found across any {self.window_duration_s:g}-second window. "
                    "Try a clearer clip with a visible face and audible speech."
                )

            n_win = len(timeline)
            p_fake = float(sum(w["p_fake"] for w in timeline) / n_win)
            p_visual = float(sum(w["p_visual"] for w in timeline) / n_win)
            p_audio = float(sum(w["p_audio"] for w in timeline) / n_win)
            w_visual = float(sum(w["w_visual"] for w in timeline) / n_win)
            w_audio = float(sum(w["w_audio"] for w in timeline) / n_win)

        return {
            "is_synthetic_preview": False,
            "prediction": "fake" if p_fake >= threshold else "real",
            "p_fake": p_fake,
            "threshold": float(threshold),
            "threshold_source": self.threshold_source,
            "threshold_method": str(self.eval_config.threshold.get("method", "youden_j")),
            "scores": {"fused": p_fake, "visual": p_visual, "audio": p_audio},
            "reliability": {"visual": w_visual, "audio": w_audio},
            "quality": {
                "face_detection_rate": float(sum(w["face_detection_rate"] for w in timeline) / n_win),
                "blur_variance": float(sum(w["blur_variance"] for w in timeline) / n_win),
                "luminance_mean": float(sum(w["luminance_mean"] for w in timeline) / n_win),
                "voice_activity_fraction": float(sum(w["voice_activity_fraction"] for w in timeline) / n_win),
                "clipped_sample_ratio": float(sum(w["clipped_sample_ratio"] for w in timeline) / n_win),
                "snr_proxy_db": float(sum(w["snr_proxy_db"] for w in timeline) / n_win),
                "visual_missing": all(w["visual_missing"] for w in timeline),
                "audio_missing": all(w["audio_missing"] for w in timeline),
            },
            "timeline": timeline,
            "window_duration_s": self.window_duration_s,
            "video": video_info,
            "checkpoint": self.checkpoint_path.name,
            "checkpoint_sha256": self.checkpoint_sha256,
            "clip_sha256": clip_sha256,
        }
