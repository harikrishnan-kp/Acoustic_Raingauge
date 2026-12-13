import logging
import shutil
import subprocess
import threading
from typing import Optional

from utils.dir import get_base_dir
from utils.helper import load_device_config

logger = logging.getLogger(__name__)

# Only one process may drive the RFM95 radio at a time (the acoustic and the
# mechanical gauge may share a Pi in training mode).
_RADIO_LOCK = threading.Lock()

_TTN_ABP_SEND_PATH = get_base_dir() / "lmic_rpi" / "examples" / "ttn-abp-send" / "ttn-abp-send"

_DEFAULT_MEASUREMENTS = {
    "acoustic": "acoustic raingauge",
    "mechanical": "pi_davis_raingauge",
}


def _ttn_abp_send_binary() -> str:
    """Prefer the binary built inside the repo, fall back to PATH."""
    if _TTN_ABP_SEND_PATH.exists():
        return str(_TTN_ABP_SEND_PATH)
    return shutil.which("ttn-abp-send") or "ttn-abp-send"


class Connectivity:
    """
    Sends readings either to InfluxDB (over the internet) or to ChirpStack
    (over LoRaWAN, via the ``ttn-abp-send`` binary).

    Device settings come from ``config/cfg.json`` (or ``cfg.local.json``)
    under the ``device_type`` key ("acoustic" or "mechanical").
    """

    LORA_RETRIES = 3
    LORA_TIMEOUT_SEC = 60

    def __init__(self, device_type: str, device_config: Optional[dict] = None):
        cfg = (device_config or load_device_config())[device_type]
        self.device_name = cfg["name"]
        self.device_location = cfg["location"]
        self.communication = cfg["communication"].upper()
        self.measurement = cfg.get("measurement", _DEFAULT_MEASUREMENTS.get(device_type, device_type))
        self.lorawan_cfg = cfg.get("lorawan", {})
        self.influxdb_cfg = cfg.get("influxdb", {})
        self.client = None

        if self.communication == "LORAWAN":
            self.setup_lorawan_txn()
        elif self.communication in ("WIFI", "INFLUXDB"):
            self.setup_influxdb_txn()
        else:
            raise ValueError(
                f"Unknown communication '{cfg['communication']}' for {device_type}; "
                "use LORAWAN or WIFI"
            )

    def setup_lorawan_txn(self) -> None:
        self.dev_addr = self.lorawan_cfg["dev_addr"]
        self.nwk_skey = self.lorawan_cfg["nwk_skey"]
        self.app_skey = self.lorawan_cfg["app_skey"]
        self.use_led = int(bool(self.lorawan_cfg.get("use_led", 1)))
        self.ttn_binary = _ttn_abp_send_binary()

    def setup_influxdb_txn(self) -> None:
        import influxdb_client
        from influxdb_client.client.write_api import SYNCHRONOUS

        self.url = self.influxdb_cfg["url"]
        self.org = self.influxdb_cfg["org"]
        self.bucket = self.influxdb_cfg["bucket"]
        self.client = influxdb_client.InfluxDBClient(
            url=self.url, token=self.influxdb_cfg["token"], org=self.org, timeout=30_000
        )
        self.write_api = self.client.write_api(write_options=SYNCHRONOUS)

    def send_to_influxdb(self, rain, solar_V=None, battery_V=None, solar_I=None, battery_I=None) -> bool:
        """
        Write a point directly to InfluxDB. Fields that are ``None`` are omitted.
        """
        import influxdb_client

        fields = {
            "rain": rain,
            "solar voltage": solar_V,
            "battery voltage": battery_V,
            "solar current": solar_I,
            "battery current": battery_I,
        }
        try:
            point = influxdb_client.Point(self.measurement).tag("location", self.device_location)
            for key, value in fields.items():
                if value is not None:
                    point = point.field(key, float(value))
            self.write_api.write(bucket=self.bucket, org=self.org, record=point)
            return True
        except Exception as exc:
            logger.error("InfluxDB writing failed: %s", exc)
            return False

    def send_to_chirpstack(self, rain, solar_V=None, battery_V=None, solar_I=None, battery_I=None) -> bool:
        """
        Send one uplink to ChirpStack via LoRaWAN. Missing values are sent as 0.
        """
        values = [rain, solar_V, battery_V, solar_I, battery_I]
        cmd = [
            self.ttn_binary,
            self.dev_addr,
            self.nwk_skey,
            self.app_skey,
            *(f"{0.0 if v is None else float(v):.2f}" for v in values),
            str(self.use_led),
        ]
        with _RADIO_LOCK:
            for attempt in range(1, self.LORA_RETRIES + 1):
                try:
                    result = subprocess.run(cmd, timeout=self.LORA_TIMEOUT_SEC, capture_output=True)
                    if result.returncode == 0:
                        return True
                    logger.warning(
                        "ttn-abp-send failed (attempt %d/%d, code %d): %s",
                        attempt, self.LORA_RETRIES, result.returncode,
                        result.stderr.decode(errors="replace").strip(),
                    )
                except subprocess.TimeoutExpired:
                    logger.warning("ttn-abp-send timed out (attempt %d/%d)", attempt, self.LORA_RETRIES)
                except OSError as exc:
                    logger.error("Cannot run %s: %s", self.ttn_binary, exc)
                    return False
        return False

    def send_data(self, rain, solar_V=None, battery_V=None, solar_I=None, battery_I=None) -> bool:
        if self.communication == "LORAWAN":
            return self.send_to_chirpstack(rain, solar_V, battery_V, solar_I, battery_I)
        return self.send_to_influxdb(rain, solar_V, battery_V, solar_I, battery_I)

    def close(self) -> None:
        if self.client is not None:
            self.client.close()
            self.client = None
