"""Test inference: offline on recorded wav clips, or live from the microphone."""
from __future__ import annotations

import logging
import threading
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

from .config import parse_timestamp_name
from .estimator import RainfallEstimator
from .logs import append_csv, format_csv_time

logger = logging.getLogger(__name__)

ESTIMATE_HEADER = ["time", "rainfall_estimate"]


def infer_folder(est: RainfallEstimator, audio_dir: Path, out_csv: Path,
                 clip_sec: float, window_sec: float) -> int:
    """
    Group the clips in ``audio_dir`` chronologically into windows of
    ``window_sec / clip_sec`` files and estimate each window. Rows are
    timestamped with the end of the window's last clip. Returns the window count.
    """
    clips_per_window = max(1, int(round(window_sec / clip_sec)))
    wavs = sorted(Path(audio_dir).glob("*.wav"), key=lambda p: parse_timestamp_name(p.name))
    if len(wavs) < clips_per_window:
        logger.warning("Only %d clips in %s, need %d for one window", len(wavs), audio_dir, clips_per_window)
    n = 0
    for i in range(0, len(wavs) - clips_per_window + 1, clips_per_window):
        window = wavs[i:i + clips_per_window]
        end = parse_timestamp_name(window[-1].name) + timedelta(seconds=clip_sec)
        rain = est.estimate_files(window)
        append_csv(out_csv, ESTIMATE_HEADER, [format_csv_time(end), rain])
        logger.info("%s  estimated rainfall %.3f mm", end, rain)
        n += 1
    logger.info("Wrote %d estimates to %s", n, out_csv)
    return n


def infer_live(cfg: dict, est: RainfallEstimator, out_csv: Path, hours: Optional[float] = None,
               stop: Optional[threading.Event] = None) -> None:
    """Record from the microphone and estimate every ``window_sec`` (nothing is saved but the CSV)."""
    from .audio import AudioRecorder

    window_sec = float(cfg["window_sec"])
    stop = stop or threading.Event()
    end = datetime.now() + timedelta(hours=hours) if hours else None
    recorder = AudioRecorder.from_config(cfg, window_sec=window_sec)
    recorder.start()
    logger.info("Live inference every %ss -> %s%s", window_sec, out_csv,
                f" until {end:%Y-%m-%d %H:%M}" if end else " (Ctrl+C to stop)")
    try:
        while not stop.is_set() and (end is None or datetime.now() < end):
            window = recorder.get_window(timeout=2 * window_sec)
            if window is None:
                logger.warning("No audio received in %ss", 2 * window_sec)
                continue
            rain = est.estimate(window)
            append_csv(out_csv, ESTIMATE_HEADER, [format_csv_time(datetime.now()), rain])
            logger.info("Estimated rainfall %.3f mm", rain)
    finally:
        recorder.stop()
