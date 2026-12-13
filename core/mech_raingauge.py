import logging
import threading
from datetime import datetime, timedelta
from os import path

import RPi.GPIO as GPIO

from utils.connectivity import Connectivity
from utils.dir import create_folder, get_logs_dir
from utils.helper import time_stamp_fnamer
from utils.logging import save_csv

logger = logging.getLogger(__name__)


class DavisRainGauge:
    """
    Davis AeroCone tipping-bucket rain gauge on a GPIO interrupt pin.

    Every ``logging_interval`` seconds the tip count is converted to mm,
    appended to ``logs/<session>/davis_label.csv`` (labels for training) and
    sent through the "mechanical" device connectivity.
    """

    BUCKET_SIZE_MM = 0.2
    # More tips than this in one interval are treated as spurious and dropped.
    MAX_TIPS_PER_INTERVAL = 50
    LABEL_FILE = "davis_label.csv"

    def __init__(self, interrupt_pin: int = 13, logging_interval: int = 180, send_data: bool = True):
        self.dt_start = datetime.now()
        self.session_dir = path.join(get_logs_dir(), time_stamp_fnamer(self.dt_start))
        create_folder(self.session_dir)

        self.interrupt_pin = interrupt_pin
        self.logging_interval = logging_interval

        self.count = 0
        self.count_lock = threading.Lock()
        self._stop = threading.Event()

        self.connectivity = None
        if send_data:
            try:
                self.connectivity = Connectivity("mechanical")
            except Exception:
                logger.exception("Mechanical gauge connectivity unavailable, logging to CSV only")

        self._setup_gpio()

    def _setup_gpio(self) -> None:
        GPIO.setmode(GPIO.BCM)
        GPIO.setup(self.interrupt_pin, GPIO.IN, pull_up_down=GPIO.PUD_OFF)
        GPIO.add_event_detect(self.interrupt_pin, GPIO.RISING, callback=self.bucket_tipped, bouncetime=50)

    def reset_count(self) -> None:
        with self.count_lock:
            self.count = 0

    def bucket_tipped(self, channel) -> None:
        with self.count_lock:
            self.count += 1
            # workaround for erroneous tips
            if self.count > self.MAX_TIPS_PER_INTERVAL:
                logger.warning("More than %d tips in one interval, resetting count", self.MAX_TIPS_PER_INTERVAL)
                self.count = 0
        logger.debug("Bucket tipped")

    def calculate_rainfall(self) -> float:
        with self.count_lock:
            return round(self.count * self.BUCKET_SIZE_MM, 2)

    def read_and_reset(self) -> float:
        """Atomically read the rainfall since the last call and reset the count."""
        with self.count_lock:
            rainfall = round(self.count * self.BUCKET_SIZE_MM, 2)
            self.count = 0
        return rainfall

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        next_log_time = datetime.now() + timedelta(seconds=self.logging_interval)
        try:
            while not self._stop.is_set():
                wait_sec = (next_log_time - datetime.now()).total_seconds()
                if wait_sec > 0 and self._stop.wait(wait_sec):
                    break
                now = datetime.now()
                rainfall = self.read_and_reset()
                save_csv(now, rainfall, self.LABEL_FILE, self.session_dir)
                logger.info("Mechanical rainfall: %.2f mm", rainfall)
                if self.connectivity is not None:
                    self.connectivity.send_data(rainfall)
                next_log_time += timedelta(seconds=self.logging_interval)
        finally:
            GPIO.remove_event_detect(self.interrupt_pin)
            GPIO.cleanup(self.interrupt_pin)
            if self.connectivity is not None:
                self.connectivity.close()


if __name__ == "__main__":
    from utils.logging import configure_logging

    configure_logging()
    gauge = DavisRainGauge()
    try:
        gauge.run()
    except KeyboardInterrupt:
        logger.info("Stopping rain gauge")
