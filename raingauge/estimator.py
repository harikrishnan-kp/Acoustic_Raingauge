"""Load a trained model and estimate rainfall from audio windows."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from . import features
from .config import resolve
from .models import build_model

logger = logging.getLogger(__name__)

RUN_META = "run.json"
WEIGHTS_FILE = "model.weights.h5"


class RainfallEstimator:
    """
    Wraps a model + its feature extractor.

        est = RainfallEstimator.from_run("runs/2026_12_14_stft_cnn_lstm")
        rain_mm = est.estimate(audio_window)
    """

    def __init__(self, weights: Optional[Path], feature: str = "stft", model: str = "cnn_lstm",
                 seq_len: int = 1368000, sampling_rate: int = 8000,
                 feature_params: Optional[dict] = None):
        self.feature = feature
        self.model_name = model
        self.seq_len = int(seq_len)
        self.sampling_rate = int(sampling_rate)
        self.feature_params = feature_params or {}
        self.input_shape = features.feature_shape(feature, self.seq_len, self.sampling_rate,
                                                  self.feature_params)
        self.model = build_model(model, self.input_shape)
        if weights is not None:
            weights = resolve(weights)
            if not weights.exists():
                raise FileNotFoundError(f"Model weights not found: {weights}")
            self.model.load_weights(str(weights))
            logger.info("Loaded %s/%s weights from %s", feature, model, weights)

    @classmethod
    def from_run(cls, run_dir) -> "RainfallEstimator":
        run_dir = resolve(run_dir)
        meta = json.loads((run_dir / RUN_META).read_text())
        return cls(run_dir / WEIGHTS_FILE, meta["feature"], meta["model"], meta["seq_len"],
                   meta["sampling_rate"], meta.get("feature_params"))

    @classmethod
    def from_config(cls, cfg: dict, run: Optional[str] = None,
                    weights: Optional[str] = None) -> "RainfallEstimator":
        """Use ``run`` if given, else ``weights`` (or ``infer.weights``) with the infer feature/model."""
        if run:
            return cls.from_run(run)
        inf = cfg["infer"]
        return cls(weights or inf["weights"], inf["feature"], inf["model"], cfg["dataset"]["seq_len"],
                   cfg["audio"]["sampling_rate"], cfg["features"].get(inf["feature"]))

    def prepare_input(self, audio: np.ndarray) -> np.ndarray:
        """
        Fit audio to exactly ``seq_len`` samples: like the training data, the
        most recent samples are used; short input is zero-padded at the start.
        """
        audio = np.asarray(audio, dtype=np.float32).ravel()
        if len(audio) >= self.seq_len:
            return audio[-self.seq_len :]
        logger.warning("Audio has %d samples, padding to %d", len(audio), self.seq_len)
        return np.pad(audio, (self.seq_len - len(audio), 0))

    def featurize(self, audio: np.ndarray) -> np.ndarray:
        return features.extract(self.feature, self.prepare_input(audio), self.sampling_rate,
                                self.feature_params)

    def predict(self, batch: np.ndarray) -> np.ndarray:
        """Raw model output for a batch of features (not clipped)."""
        return self.model.predict(batch, verbose=0).reshape(-1)

    def estimate(self, audio: np.ndarray) -> float:
        """Rainfall (mm) for one audio window; negative predictions are clipped to 0."""
        return max(0.0, float(self.predict(self.featurize(audio)[np.newaxis])[0]))

    def estimate_files(self, file_paths: Sequence[Path]) -> float:
        """Rainfall for chronologically ordered wav files, concatenated."""
        import librosa
        segments = [librosa.load(str(fp), sr=self.sampling_rate)[0] for fp in file_paths]
        return self.estimate(np.concatenate(segments) if segments else np.zeros(0, np.float32))
