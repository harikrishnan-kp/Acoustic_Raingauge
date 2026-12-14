"""Data collection on the Raspberry Pi.

A session records every clip to ``<data_dir>/<session>/wav/`` and the Davis
gauge rainfall every ``window_sec`` to ``<data_dir>/<session>/davis_label.csv``.
With an estimator it also logs live estimates to ``estimates.csv`` so the
model can be checked against the gauge while collecting.
"""
from __future__ import annotations

import logging
import threading
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

from .audio import AudioRecorder
from .config import ensure_dir, timestamp_name
from .logs import append_csv, format_csv_time

logger = logging.getLogger(__name__)

LABEL_FILE = "davis_label.csv"
ESTIMATE_FILE = "estimates.csv"


def new_session_dir(cfg: dict) -> Path:
    """Creates a session folder named after the current time.

    Args:
        cfg: Loaded config (uses ``paths.data_dir``).

    Returns:
        The new folder, e.g. ``data/2026_12_14_09_57_46_066732``.
    """
    return ensure_dir(Path(cfg["paths"]["data_dir"]) / timestamp_name(datetime.now()))


def collect(cfg: dict, session_dir: Path, hours: Optional[float] = None, davis: bool = True,
            estimator=None, stop: Optional[threading.Event] = None) -> None:
    """Runs a data collection session.

    Blocks until ``hours`` have passed, ``stop`` is set, or the process is
    interrupted. The recorder and gauge are stopped on exit.

    Args:
        cfg: Loaded config.
        session_dir: Folder for ``wav/``, the label CSV and estimates.
        hours: Session length. Defaults to ``collect.hours``.
        davis: Log Davis gauge labels (needs ``RPi.GPIO``).
        estimator: Optional :class:`~raingauge.estimator.RainfallEstimator`;
            if given, each window is also estimated and logged to
            ``estimates.csv``.
        stop: Event that ends the session when set.
    """
    hours = float(hours if hours is not None else cfg["collect"]["hours"])
    window_sec = float(cfg["window_sec"])
    stop = stop or threading.Event()
    end = datetime.now() + timedelta(hours=hours)

    recorder = AudioRecorder.from_config(cfg, save_dir=session_dir / "wav",
                                         window_sec=window_sec if estimator else None)
    gauge = None
    if davis:
        from .davis import DavisRainGauge
        gauge = DavisRainGauge.from_config(cfg, session_dir / LABEL_FILE)

    recorder.start()
    if gauge:
        threading.Thread(target=gauge.run, name="davis", daemon=True).start()
    logger.info("Collecting into %s until %s (davis=%s, live inference=%s)",
                session_dir, f"{end:%Y-%m-%d %H:%M}", bool(gauge), estimator is not None)

    last_report = datetime.now()
    try:
        while not stop.is_set() and datetime.now() < end:
            if estimator is not None:
                window = recorder.get_window(timeout=min(2 * window_sec, _seconds_left(end) + 1))
                if window is not None:
                    rain = estimator.estimate(window)
                    append_csv(session_dir / ESTIMATE_FILE, ["time", "rainfall_estimate"],
                               [format_csv_time(datetime.now()), rain])
                    logger.info("Estimated rainfall %.3f mm", rain)
            else:
                stop.wait(min(60.0, _seconds_left(end)))
            if datetime.now() - last_report >= timedelta(hours=1):
                last_report = datetime.now()
                logger.info("%d clips recorded, %s left", recorder.clips_recorded,
                            str(end - datetime.now()).split(".")[0])
        logger.info("Collection finished: %d clips in %s", recorder.clips_recorded, session_dir)
    finally:
        recorder.stop()
        if gauge:
            gauge.stop()


def _seconds_left(end: datetime) -> float:
    """Returns the seconds until ``end``, never negative.

    Args:
        end: Target time.

    Returns:
        Remaining seconds.
    """
    return max(0.0, (end - datetime.now()).total_seconds())
