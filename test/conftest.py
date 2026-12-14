"""Shared fixtures. The repo root is put on sys.path so ``import raingauge`` works anywhere."""
import os
import sys
import wave
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

# Tests run on CPU: deterministic and independent of the local CUDA/cuDNN setup.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from raingauge.config import load_config, timestamp_name  # noqa: E402

SR = 1000          # tiny sample rate keeps synthetic tests fast
CLIP_SEC = 10
WINDOW_SEC = 30
SEQ_LEN = 25000    # 25 s of the 30 s window


@pytest.fixture
def cfg(tmp_path):
    """Default config scaled down for synthetic data, writing into tmp_path."""
    c = load_config(overrides=[
        f"audio.sampling_rate={SR}", "audio.resolution=S16", f"audio.clip_sec={CLIP_SEC}",
        f"window_sec={WINDOW_SEC}", f"dataset.seq_len={SEQ_LEN}",
        "train.epochs=1", "train.batch_size=4", "train.model=lstm", "train.zero_ratio=null",
        "features.logmel={n_mels: 16, hop_length: 256}",
    ])
    for key in ("data_dir", "datasets_dir", "runs_dir", "logs_dir"):
        c["paths"][key] = str(tmp_path / key)
    return c


def _write_wav(path: Path, audio: np.ndarray, sr: int = SR) -> None:
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


@pytest.fixture
def write_wav():
    return _write_wav


@pytest.fixture
def session(tmp_path):
    """
    A fake collect session: 10 minutes of 10 s clips plus Davis labels every
    30 s. Louder noise = more rain, so the windows are learnable.
    Returns (session_dir, start_time, rain_per_label).
    """
    rng = np.random.default_rng(0)
    sdir = tmp_path / "session"
    wav_dir = sdir / "wav"
    wav_dir.mkdir(parents=True)
    start = datetime(2024, 11, 4, 12, 0, 0)
    n_labels = 20
    rain = np.round(rng.choice([0.0, 0.2, 0.4, 0.8], size=n_labels), 1)
    for k in range(n_labels):
        for j in range(WINDOW_SEC // CLIP_SEC):
            t = start + timedelta(seconds=k * WINDOW_SEC + j * CLIP_SEC)
            audio = rng.normal(0, 0.01 + 0.2 * rain[k], CLIP_SEC * SR)
            _write_wav(wav_dir / f"{timestamp_name(t)}.wav", audio)
    lines = ["time,rainfall"]
    for k in range(n_labels):
        t = start + timedelta(seconds=(k + 1) * WINDOW_SEC)
        lines.append(f"{t:%Y-%m-%d %H:%M:%S.%f},{rain[k]}")
    (sdir / "davis_label.csv").write_text("\n".join(lines) + "\n")
    return sdir, start, rain
