"""Audio feature extractors. Each returns a 2-D float32 array (feature, time)."""
from __future__ import annotations

from functools import lru_cache
from typing import Callable, Dict, Tuple

import numpy as np


def stft(audio: np.ndarray, sr: int, **kw) -> np.ndarray:
    import librosa
    return np.abs(librosa.stft(audio, **kw))


def mfcc(audio: np.ndarray, sr: int, **kw) -> np.ndarray:
    import librosa
    kw.setdefault("n_mfcc", 13)
    return librosa.feature.mfcc(y=audio, sr=sr, **kw)


def chroma(audio: np.ndarray, sr: int, **kw) -> np.ndarray:
    import librosa
    return librosa.feature.chroma_stft(y=audio, sr=sr, **kw)


FEATURES: Dict[str, Callable[..., np.ndarray]] = {"stft": stft, "mfcc": mfcc, "chroma": chroma}


def get_feature(name: str) -> Callable[..., np.ndarray]:
    try:
        return FEATURES[name]
    except KeyError:
        raise ValueError(f"Unknown feature '{name}', choose from {sorted(FEATURES)}") from None


def extract(name: str, audio: np.ndarray, sr: int, params: dict | None = None) -> np.ndarray:
    """Feature of one audio window, shaped (feature, time, 1) for the models."""
    out = get_feature(name)(np.asarray(audio, dtype=np.float32), sr, **(params or {}))
    return out.astype(np.float32)[..., np.newaxis]


def feature_shape(name: str, seq_len: int, sr: int, params: dict | None = None) -> Tuple[int, int, int]:
    return _feature_shape(name, seq_len, sr, tuple(sorted((params or {}).items())))


@lru_cache(maxsize=None)
def _feature_shape(name, seq_len, sr, params):
    return extract(name, np.zeros(seq_len, dtype=np.float32), sr, dict(params)).shape
