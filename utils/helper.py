import json
from os import path

import yaml

from .dir import get_config_dir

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


def gate_rainfall(rain_mm: float, min_threshold: float) -> float:
    """
    Suppress small false positives from the acoustic model: rain is reported
    only when the accumulated estimate reaches ``min_threshold``.
    """
    return float(rain_mm) if rain_mm >= min_threshold else 0.0


# loading general config
config = load_config("config.yaml")
