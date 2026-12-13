import json
import logging
from datetime import datetime
from os import path, remove
from typing import Optional

import yaml

from .dir import get_config_dir

logger = logging.getLogger(__name__)

DEVICE_CONFIG_NAME = "cfg.json"
# Untracked copy of cfg.json holding real credentials (git-ignored).
LOCAL_DEVICE_CONFIG_NAME = "cfg.local.json"


def load_config(config_name: str = "config.yaml") -> dict:
    """
    Load and return a YAML config file from the config directory.
    """
    with open(path.join(get_config_dir(), config_name)) as file:
        return yaml.safe_load(file)


def load_device_config() -> dict:
    """
    Load per-device settings (name, location, InfluxDB / LoRaWAN credentials).

    ``config/cfg.local.json`` is used when present so real credentials never
    have to be written into the tracked ``config/cfg.json`` template.
    """
    config_dir = get_config_dir()
    local_path = config_dir / LOCAL_DEVICE_CONFIG_NAME
    cfg_path = local_path if local_path.exists() else config_dir / DEVICE_CONFIG_NAME
    with open(cfg_path) as file:
        return json.load(file)


def time_stamp_fnamer(tstamp: datetime) -> str:
    """
    Generate a file name from a timestamp: ``yyyy_mm_dd_hh_mm_ss_microsec``.
    """
    return tstamp.strftime("%Y_%m_%d_%H_%M_%S_%f")


def gate_rainfall(
    rain_mm: float,
    moisture: Optional[float],
    min_threshold: float,
    moisture_threshold: float,
) -> float:
    """
    Suppress false positives from the acoustic model.

    Rain is reported only when the accumulated estimate reaches
    ``min_threshold`` and the moisture sensor reading is below
    ``moisture_threshold`` (wet). When the moisture sensor is unavailable
    (``None``) only the rain threshold is applied.
    """
    if rain_mm < min_threshold:
        return 0.0
    if moisture is not None and moisture >= moisture_threshold:
        return 0.0
    return float(rain_mm)


def delete_files(file_paths) -> None:
    """
    Delete the given files, logging (not raising) on failure.
    """
    for file_path in file_paths:
        try:
            if path.exists(file_path):
                remove(file_path)
                logger.debug("Deleted: %s", file_path)
            else:
                logger.warning("File does not exist: %s", file_path)
        except OSError as exc:
            logger.error("Error deleting %s: %s", file_path, exc)


# loading general config
config = load_config("config.yaml")
