"""Audio feature extractors. Each returns a 2-D float32 array (feature, time)."""
from __future__ import annotations

from functools import lru_cache
from typing import Callable, Dict, Tuple

import numpy as np


def stft(audio: np.ndarray, sr: int, **kw) -> np.ndarray:
    """Computes the magnitude short-time Fourier transform.

    Args:
        audio: Mono audio samples.
        sr: Sample rate in Hz (unused; kept for a uniform signature).
        **kw: Extra arguments for ``librosa.stft`` (e.g. ``n_fft``).

    Returns:
        Array of shape (1 + n_fft // 2, frames).
    """
    import librosa
    return np.abs(librosa.stft(audio, **kw))


def mfcc(audio: np.ndarray, sr: int, **kw) -> np.ndarray:
    """Computes mel-frequency cepstral coefficients.

    Args:
        audio: Mono audio samples.
        sr: Sample rate in Hz.
        **kw: Extra arguments for ``librosa.feature.mfcc``; ``n_mfcc``
            defaults to 13.

    Returns:
        Array of shape (n_mfcc, frames).
    """
    import librosa
    kw.setdefault("n_mfcc", 13)
    return librosa.feature.mfcc(y=audio, sr=sr, **kw)


def chroma(audio: np.ndarray, sr: int, **kw) -> np.ndarray:
    """Computes the chromagram.

    Args:
        audio: Mono audio samples.
        sr: Sample rate in Hz.
        **kw: Extra arguments for ``librosa.feature.chroma_stft``.

    Returns:
        Array of shape (12, frames).
    """
    import librosa
    return librosa.feature.chroma_stft(y=audio, sr=sr, **kw)


def logmel(audio: np.ndarray, sr: int, **kw) -> np.ndarray:
    """Computes a log-scaled mel spectrogram in absolute dB.

    The reference level is fixed (1.0), not the loudest frame, so the overall
    loudness, which tracks rain intensity, is preserved.

    Args:
        audio: Mono audio samples.
        sr: Sample rate in Hz.
        **kw: Extra arguments for ``librosa.feature.melspectrogram``;
            ``n_mels`` defaults to 64.

    Returns:
        Array of shape (n_mels, frames) in dB (about -100 to 0).
    """
    import librosa
    kw.setdefault("n_mels", 64)
    mel = librosa.feature.melspectrogram(y=audio, sr=sr, **kw)
    return librosa.power_to_db(mel, ref=1.0, amin=1e-10, top_db=None)


FEATURES: Dict[str, Callable[..., np.ndarray]] = {
    "stft": stft, "mfcc": mfcc, "chroma": chroma, "logmel": logmel,
}


def get_feature(name: str) -> Callable[..., np.ndarray]:
    """Looks up a feature extractor by name.

    Args:
        name: Key of :data:`FEATURES`.

    Returns:
        The extractor function.

    Raises:
        ValueError: If the name is unknown.
    """
    try:
        return FEATURES[name]
    except KeyError:
        raise ValueError(f"Unknown feature '{name}', choose from {sorted(FEATURES)}") from None


def extract(name: str, audio: np.ndarray, sr: int, params: dict | None = None) -> np.ndarray:
    """Computes a feature of one audio window in the shape the models expect.

    Args:
        name: Feature name, see :data:`FEATURES`.
        audio: Mono audio samples.
        sr: Sample rate in Hz.
        params: Extra arguments for the extractor.

    Returns:
        float32 array of shape (feature, time, 1).
    """
    out = get_feature(name)(np.asarray(audio, dtype=np.float32), sr, **(params or {}))
    return out.astype(np.float32)[..., np.newaxis]


def feature_shape(name: str, seq_len: int, sr: int, params: dict | None = None) -> Tuple[int, int, int]:
    """Returns the feature shape for ``seq_len`` samples (cached).

    Args:
        name: Feature name.
        seq_len: Number of audio samples per window.
        sr: Sample rate in Hz.
        params: Extra arguments for the extractor.

    Returns:
        The (feature, time, 1) shape, used as the model input shape.
    """
    return _feature_shape(name, seq_len, sr, tuple(sorted((params or {}).items())))


@lru_cache(maxsize=None)
def _feature_shape(name, seq_len, sr, params):
    """Cached helper for :func:`feature_shape`; runs the extractor on silence.

    Args:
        name: Feature name.
        seq_len: Number of audio samples.
        sr: Sample rate in Hz.
        params: Extractor arguments as a sorted tuple of items (hashable).

    Returns:
        The (feature, time, 1) shape.
    """
    return extract(name, np.zeros(seq_len, dtype=np.float32), sr, dict(params)).shape
