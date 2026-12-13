import wave
from datetime import datetime

import numpy as np
import pytest

from core.audio_rec import AudioBuffer, AudioManager, pcm_to_float, sample_dtype


def test_audio_buffer_windows():
    buffer = AudioBuffer(sampling_rate=10, process_window_sec=1.0)
    buffer.add(np.arange(25))
    windows = buffer.get_windows()
    assert len(windows) == 2
    np.testing.assert_array_equal(windows[1], np.arange(10, 20))
    assert len(buffer.buffer) == 5
    assert not buffer.is_ready()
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


def _clip(manager, value):
    n = int(manager.clip_sec * manager.sampling_rate)
    return np.full(n, value, dtype=manager.dtype).tobytes()


def test_handle_clip_builds_windows_and_saves_wavs(tmp_path):
    manager = AudioManager(save_audio=True, data_dir=tmp_path)
    clips_per_window = int(round(manager._buffer.window_samples / (manager.clip_sec * manager.sampling_rate)))

    assert manager.get_window(timeout=0) is None
    for i in range(clips_per_window):
        manager.handle_clip(_clip(manager, i), datetime(2024, 1, 1, 0, 0, i))

    window = manager.get_window(timeout=0)
    assert window is not None
    assert window.dtype == np.float32
    assert len(window) == manager._buffer.window_samples

    saved = sorted(tmp_path.glob("*.wav"))
    assert len(saved) == clips_per_window
    assert saved[0].name == "2024_01_01_00_00_00_000000.wav"
    with wave.open(str(saved[0])) as wav_file:
        assert wav_file.getframerate() == manager.sampling_rate
        assert wav_file.getsampwidth() == manager.dtype.itemsize
        assert wav_file.getnframes() == int(manager.clip_sec * manager.sampling_rate)


def test_handle_clip_does_not_save_when_deployed(tmp_path):
    manager = AudioManager(save_audio=False, data_dir=tmp_path)
    manager.handle_clip(_clip(manager, 1), datetime.now())
    assert list(tmp_path.iterdir()) == []


def test_drops_oldest_window_when_inference_lags(tmp_path):
    manager = AudioManager(save_audio=False, window_sec=manager_clip_sec(), data_dir=tmp_path)
    for value in range(AudioManager.MAX_PENDING_WINDOWS + 1):
        manager.handle_clip(_clip(manager, value), datetime.now())
    first = manager.get_window(timeout=0)
    # window 0 was dropped, so the oldest remaining window holds value 1
    assert first[0] == pytest.approx(1 / 2 ** 31)


def manager_clip_sec():
    from utils.helper import config
    return float(config["sample_duration_sec"])
