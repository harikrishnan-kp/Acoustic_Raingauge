import logging
import signal
import threading
from datetime import datetime, timedelta
from os import path
from typing import Callable, Optional

from core.audio_rec import AudioManager
from core.model import RainfallEstimator
from utils.connectivity import Connectivity
from utils.dir import get_logs_dir
from utils.helper import config, gate_rainfall
from utils.logging import append_csv, configure_logging, format_csv_time, log_time_remaining

logger = logging.getLogger("main")


def _init_optional(name: str, factory: Callable):
    """Create an optional sensor; log and continue without it on failure."""
    try:
        return factory()
    except Exception as exc:
        logger.warning("%s unavailable, continuing without it: %s", name, exc)
        return None


class AcousticRaingauge:
    """
    Records audio continuously, estimates rainfall every ``infer_interval_sec``
    and sends the (moisture-gated) result every ``db_write_interval_min``.

    Field deployed: inference + reporting only.
    Training mode (``field_deployed: false``): additionally saves every wav
    clip, runs the Davis mechanical gauge for labels, logs estimates to CSV,
    and stops after ``record_hours``.
    """

    def __init__(self):
        self.deployed = bool(config["field_deployed"])
        self.infer_interval_sec = int(config["infer_interval_sec"])
        self.db_write_every = max(1, round(config["db_write_interval_min"] * 60 / self.infer_interval_sec))
        self.min_threshold = float(config["min_threshold"])
        self.moisture_threshold = float(config["moisture_threshold"])
        self.end_time: Optional[datetime] = (
            None if self.deployed else datetime.now() + timedelta(hours=config["record_hours"])
        )
        self.rain_log_path = path.join(get_logs_dir(), config["rain_log_filename"])

        self.acoustic_model = RainfallEstimator()
        self.audio_recorder = AudioManager(save_audio=not self.deployed)
        self.connectivity = Connectivity("acoustic")

        import plugins

        self.battery = _init_optional("Battery monitor", lambda: plugins.BatteryMonitor())
        self.moisture_sensor = _init_optional("Moisture sensor", lambda: plugins.MoistureSensor())

        self.mech_raingauge = None
        if not self.deployed:
            from core.mech_raingauge import DavisRainGauge

            self.mech_raingauge = DavisRainGauge(logging_interval=self.infer_interval_sec)

    def _read_moisture(self) -> Optional[float]:
        if self.moisture_sensor is None:
            return None
        try:
            return self.moisture_sensor.get_data()
        except Exception as exc:
            logger.warning("Moisture sensor read failed: %s", exc)
            return None

    def _read_battery(self) -> tuple:
        if self.battery is None:
            return None, None, None, None
        try:
            return self.battery.get_dataframe()
        except Exception as exc:
            logger.warning("Battery monitor read failed: %s", exc)
            return None, None, None, None

    def _finished(self) -> bool:
        return self.end_time is not None and datetime.now() >= self.end_time

    def run(self) -> None:
        rain_acc, n_estimates = 0.0, 0
        self.audio_recorder.start()
        if self.mech_raingauge is not None:
            threading.Thread(target=self.mech_raingauge.run, name="davis", daemon=True).start()
        logger.info("Started (%s mode)", "deployed" if self.deployed else "training")

        try:
            while not self._finished():
                window = self.audio_recorder.get_window(timeout=2 * self.infer_interval_sec)
                if window is None:
                    logger.warning("No audio received in %ss", 2 * self.infer_interval_sec)
                    continue

                dt_now = datetime.now()
                rain_mm = self.acoustic_model.estimate_rainfall(window)
                moisture = self._read_moisture()
                logger.info("Estimated rainfall: %.3f mm, moisture: %s", rain_mm, moisture)

                if not self.deployed:
                    append_csv(
                        self.rain_log_path,
                        ["time_stamp", "rainfall_estimate", "moisture"],
                        [format_csv_time(dt_now), rain_mm, moisture],
                    )
                    log_time_remaining(logger, self.end_time)

                rain_acc += rain_mm
                n_estimates += 1
                if n_estimates >= self.db_write_every:
                    report = gate_rainfall(rain_acc, moisture, self.min_threshold, self.moisture_threshold)
                    self.connectivity.send_data(report, *self._read_battery())
                    rain_acc, n_estimates = 0.0, 0

            logger.info("Finished data logging at %s", datetime.now())
        except KeyboardInterrupt:
            logger.info("Execution interrupted by user")
        finally:
            self.audio_recorder.stop()
            if self.mech_raingauge is not None:
                self.mech_raingauge.stop()
            self.connectivity.close()


def _handle_sigterm(signum, frame):
    # systemd stops the service with SIGTERM; unwind so cleanup runs.
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _handle_sigterm)
    configure_logging(log_file=None if config["field_deployed"] else config["audio_log_filename"])
    AcousticRaingauge().run()
