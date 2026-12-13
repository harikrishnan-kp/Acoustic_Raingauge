import logging
import signal

from core.audio_rec import AudioManager
from core.model import RainfallEstimator
from utils.connectivity import Connectivity
from utils.helper import config, gate_rainfall
from utils.logging import configure_logging

logger = logging.getLogger("main")


class AcousticRaingauge:
    """
    Records audio continuously, estimates rainfall every ``infer_interval_sec``
    and sends the accumulated estimate (with battery data) every
    ``db_write_interval_min``.
    """

    def __init__(self):
        self.infer_interval_sec = int(config["infer_interval_sec"])
        self.db_write_every = max(1, round(config["db_write_interval_min"] * 60 / self.infer_interval_sec))
        self.min_threshold = float(config["min_threshold"])

        self.acoustic_model = RainfallEstimator()
        self.audio_recorder = AudioManager()
        self.connectivity = Connectivity("acoustic")
        self.battery = self._init_battery()

    @staticmethod
    def _init_battery():
        """The battery monitor is optional; continue without it on failure."""
        try:
            from plugins.battery_monitor import BatteryMonitor

            return BatteryMonitor()
        except Exception as exc:
            logger.warning("Battery monitor unavailable, continuing without it: %s", exc)
            return None

    def _read_battery(self) -> tuple:
        if self.battery is None:
            return None, None, None, None
        try:
            return self.battery.get_dataframe()
        except Exception as exc:
            logger.warning("Battery monitor read failed: %s", exc)
            return None, None, None, None

    def run(self) -> None:
        rain_acc, n_estimates = 0.0, 0
        self.audio_recorder.start()
        logger.info("Started")

        try:
            while True:
                window = self.audio_recorder.get_window(timeout=2 * self.infer_interval_sec)
                if window is None:
                    logger.warning("No audio received in %ss", 2 * self.infer_interval_sec)
                    continue

                rain_mm = self.acoustic_model.estimate_rainfall(window)
                logger.info("Estimated rainfall: %.3f mm", rain_mm)

                rain_acc += rain_mm
                n_estimates += 1
                if n_estimates >= self.db_write_every:
                    report = gate_rainfall(rain_acc, self.min_threshold)
                    self.connectivity.send_data(report, *self._read_battery())
                    rain_acc, n_estimates = 0.0, 0
        except KeyboardInterrupt:
            logger.info("Execution interrupted by user")
        finally:
            self.audio_recorder.stop()
            self.connectivity.close()


def _handle_sigterm(signum, frame):
    # systemd stops the service with SIGTERM; unwind so cleanup runs.
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _handle_sigterm)
    configure_logging()
    AcousticRaingauge().run()
