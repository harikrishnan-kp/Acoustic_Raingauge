from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("librosa")

from raingauge import dataset  # noqa: E402
from raingauge.config import timestamp_name  # noqa: E402

SR, WINDOW_SEC, SEQ_LEN = 1000, 30, 25000  # must match test/conftest.py


def test_prepare_builds_windows(cfg, session, tmp_path):
    sdir, start, rain = session
    out = dataset.prepare([sdir / "wav"], [sdir / "davis_label.csv"], tmp_path / "ds", cfg)
    index, meta = dataset.load_dataset(out)
    assert meta["windows"] == len(index) == len(rain)
    assert meta["seq_len"] == SEQ_LEN
    np.testing.assert_allclose(index["target"], rain)
    w = np.load(index["path"][0])
    assert w.shape == (SEQ_LEN,) and w.dtype == np.float32


def test_window_audio_trims_clips_to_window(tmp_path, write_wav):
    # Clips with known constant values, starting 5 s off the window grid.
    wav = tmp_path / "wav"
    wav.mkdir()
    start = datetime(2024, 1, 1, 0, 0, 5)
    for i in range(5):
        write_wav(wav / f"{timestamp_name(start + timedelta(seconds=10 * i))}.wav",
                  np.full(10 * SR, (i + 1) / 10))
    stitcher = dataset.WindowStitcher(dataset.list_clips([wav]), SR, WINDOW_SEC)
    audio = stitcher.window_audio(datetime(2024, 1, 1, 0, 0, 40))  # window 00:10 .. 00:40
    assert len(audio) == 30 * SR
    values = np.round(audio[:: SR * 5], 1)   # one sample every 5 s
    np.testing.assert_allclose(values, [0.1, 0.2, 0.2, 0.3, 0.3, 0.4])


def test_windows_with_missing_audio_are_skipped(cfg, session, tmp_path):
    sdir, _, rain = session
    # delete two clips of the 3rd window
    clips = sorted((sdir / "wav").glob("*.wav"))
    clips[6].unlink()
    clips[7].unlink()
    out = dataset.prepare([sdir / "wav"], [sdir / "davis_label.csv"], tmp_path / "ds", cfg)
    index, meta = dataset.load_dataset(out)
    assert meta["skipped_insufficient_audio"] == 1
    assert len(index) == len(rain) - 1


def test_false_tip_filter():
    labels = pd.DataFrame({
        "time": pd.to_datetime(["2024-01-01 05:57", "2024-01-01 06:00", "2024-01-01 07:00"]),
        "rainfall": [0.2, 0.4, 0.2],
    })
    f = {"enabled": True, "start": "05:55", "end": "06:05", "value_mm": 0.2}
    out = dataset.filter_false_tips(labels, f)
    assert list(out["rainfall"]) == [0.4, 0.2]
    assert len(dataset.filter_false_tips(labels, {**f, "enabled": False})) == 3


def test_read_labels_accepts_old_column_names(tmp_path):
    p = tmp_path / "l.csv"
    p.write_text("time_stamp,rainfall\n2024-01-01 00:03:00.0,0.2\n2024-01-01 00:03:00.0,0.2\n")
    labels = dataset.read_labels([p])
    assert len(labels) == 1 and labels["rainfall"][0] == 0.2
    bad = tmp_path / "bad.csv"
    bad.write_text("a,b\n1,2\n")
    with pytest.raises(ValueError):
        dataset.read_labels([bad])


def test_balance_zeros_and_split():
    index = pd.DataFrame({"time": range(30), "target": [0.0] * 20 + [0.2] * 10})
    balanced = dataset.balance_zeros(index, 0.2, seed=1)
    assert (balanced["target"] == 0).sum() == 2 and len(balanced) == 12
    assert dataset.balance_zeros(index, None) is index
    train, test = dataset.split(balanced, 0.25, seed=1)
    assert len(test) == 3 and len(train) == 9
    assert set(train["time"]).isdisjoint(test["time"])
    with pytest.raises(ValueError):
        dataset.split(index.head(1), 0.25)
