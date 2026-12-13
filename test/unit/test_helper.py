import pytest

from utils.dir import create_folder
from utils.helper import config, gate_rainfall, load_config, load_device_config


def test_load_config():
    cfg = load_config("config.yaml")
    assert isinstance(cfg, dict)
    for key in ("sampling_rate", "sample_duration_sec", "infer_interval_sec", "seq_len",
                "infer_model_name", "db_write_interval_min", "min_threshold"):
        assert key in cfg, key


def test_seq_len_fits_in_inference_window():
    assert config["seq_len"] <= config["infer_interval_sec"] * config["sampling_rate"]


def test_load_device_config():
    cfg = load_device_config()["acoustic"]
    assert cfg["communication"].upper() in ("LORAWAN", "WIFI", "INFLUXDB")
    assert {"dev_addr", "nwk_skey", "app_skey"} <= set(cfg["lorawan"])


def test_create_folder(tmp_path):
    target = tmp_path / "a" / "b"
    create_folder(target)
    assert target.is_dir()


@pytest.mark.parametrize(
    "rain, expected",
    [
        (1.0, 1.0),
        (0.6, 0.6),
        (0.5, 0.0),
        (0.0, 0.0),
    ],
)
def test_gate_rainfall(rain, expected):
    assert gate_rainfall(rain, min_threshold=0.6) == expected
