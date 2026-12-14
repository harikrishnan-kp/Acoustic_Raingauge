"""Davis AeroCone tipping-bucket rain gauge: the reference labels for training."""
from __future__ import annotations

import logging
import threading
from datetime import datetime, timedelta
from pathlib import Path

from .logs import append_csv, format_csv_time

logger = logging.getLogger(__name__)

LABEL_HEADER = ["time", "rainfall"]


class DavisRainGauge:
    """
    Counts bucket tips on a GPIO interrupt pin and every ``interval_sec``
    appends ``time, rainfall`` (mm in the interval just ended) to ``label_csv``.
    """

    def __init__(self, label_csv: Path, pin: int = 13, interval_sec: int = 180,
                 bucket_mm: float = 0.2, max_tips_per_interval: int = 50, gpio=None):
        self.label_csv = Path(label_csv)
        self.pin = pin
        self.interval_sec = interval_sec
        self.bucket_mm = bucket_mm
        self.max_tips = max_tips_per_interval
        self.count = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()

        if gpio is None:
            import RPi.GPIO as gpio  # only available on the Raspberry Pi
        self.gpio = gpio
        self.gpio.setmode(gpio.BCM)
        self.gpio.setup(pin, gpio.IN, pull_up_down=gpio.PUD_OFF)
        self.gpio.add_event_detect(pin, gpio.RISING, callback=self.bucket_tipped, bouncetime=50)

    @classmethod
    def from_config(cls, cfg: dict, label_csv: Path, **kwargs) -> "DavisRainGauge":
        c = cfg["collect"]
        return cls(label_csv, pin=c["davis_pin"], interval_sec=cfg["window_sec"],
                   bucket_mm=c["bucket_mm"], max_tips_per_interval=c["max_tips_per_interval"], **kwargs)

    def bucket_tipped(self, channel=None) -> None:
        with self._lock:
            self.count += 1
            if self.count > self.max_tips:
                logger.warning("More than %d tips in one interval, treating as noise and resetting",
                               self.max_tips)
                self.count = 0

    def read_and_reset(self) -> float:
        """Rainfall (mm) since the last call."""
        with self._lock:
            rainfall = round(self.count * self.bucket_mm, 2)
            self.count = 0
        return rainfall

    def log_interval(self, now: datetime) -> float:
        rainfall = self.read_and_reset()
        append_csv(self.label_csv, LABEL_HEADER, [format_csv_time(now), rainfall])
        logger.info("Davis rainfall: %.2f mm", rainfall)
        return rainfall

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        next_log = datetime.now() + timedelta(seconds=self.interval_sec)
        try:
            while not self._stop.is_set():
                wait = (next_log - datetime.now()).total_seconds()
                if wait > 0 and self._stop.wait(wait):
                    break
                self.log_interval(datetime.now())
                next_log += timedelta(seconds=self.interval_sec)
        finally:
            self.gpio.remove_event_detect(self.pin)
            self.gpio.cleanup(self.pin)
