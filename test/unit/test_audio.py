import wave
from datetime import datetime

import numpy as np
import pytest

from raingauge.audio import AudioBuffer, AudioRecorder, pcm_to_float, sample_dtype


def test_audio_buffer_windows():
    buffer = AudioBuffer(sampling_rate=10, window_sec=1.0)
    buffer.add(np.arange(25))
    windows = buffer.get_windows()
    assert len(windows) == 2
    np.testing.assert_array_equal(windows[1], np.arange(10, 20))
    assert len(buffer.buffer) == 5
    buffer.add(None)
    buffer.add([])
    assert len(buffer.buffer) == 5


@pytest.mark.parametrize("resolution, itemsize", [("S16", 2), ("S16_LE", 2), ("S32", 4), ("s32_le", 4)])
def test_sample_dtype(resolution, itemsize):
    assert sample_dtype(resolution).itemsize == itemsize


def test_sample_dtype_rejects_unknown():
    with pytest.raises(ValueError):
        sample_dtype("FLOAT_LE")


def test_pcm_to_float_scaling():
    dtype = np.dtype("<i4")
    raw = np.array([0, 2**30, -(2**31)], dtype=dtype).tobytes()
    np.testing.assert_allclose(pcm_to_float(raw, dtype), [0.0, 0.5, -1.0])


def test_pcm_to_float_stereo_to_mono():
    dtype = np.dtype("<i2")
    raw = np.array([2**14, 0, -(2**14), -(2**14)], dtype=dtype).tobytes()
    np.testing.assert_allclose(pcm_to_float(raw, dtype, channels=2), [0.25, -0.5])


def _clip(rec, value):
    return np.full(int(rec.clip_sec * rec.sampling_rate), value, dtype=rec.dtype).tobytes()


def test_handle_clip_saves_wavs_and_builds_windows(tmp_path):
    rec = AudioRecorder(100, "S32", clip_sec=1, window_sec=3, save_dir=tmp_path)
    assert rec.get_window(timeout=0) is None
    for i in range(3):
        rec.handle_clip(_clip(rec, i), datetime(2024, 1, 1, 0, 0, i))

    window = rec.get_window(timeout=0)
    assert window.dtype == np.float32 and len(window) == 300
    saved = sorted(tmp_path.glob("*.wav"))
    assert [p.name for p in saved][0] == "2024_01_01_00_00_00_000000.wav"
    assert len(saved) == 3 and rec.clips_recorded == 3
    with wave.open(str(saved[0])) as w:
        assert (w.getframerate(), w.getsampwidth(), w.getnframes()) == (100, 4, 100)


def test_record_only_mode_keeps_no_windows(tmp_path):
    rec = AudioRecorder(100, "S16", clip_sec=1, save_dir=tmp_path)
    rec.handle_clip(_clip(rec, 1), datetime.now())
    assert rec.get_window(timeout=0) is None
    assert len(list(tmp_path.glob("*.wav"))) == 1


def test_no_save_dir_writes_nothing(tmp_path):
    rec = AudioRecorder(100, "S16", clip_sec=1, window_sec=1)
    rec.handle_clip(_clip(rec, 1), datetime.now())
    assert rec.get_window(timeout=0) is not None
    assert list(tmp_path.iterdir()) == []


def test_drops_oldest_window_when_inference_lags():
    rec = AudioRecorder(100, "S32", clip_sec=1, window_sec=1)
    for value in range(AudioRecorder.MAX_PENDING_WINDOWS + 1):
        rec.handle_clip(_clip(rec, value), datetime.now())
    assert rec.get_window(timeout=0)[0] == pytest.approx(1 / 2 ** 31)
