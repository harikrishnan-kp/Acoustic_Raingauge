import csv
from datetime import datetime

import pytest

from utils.dir import create_folder
from utils.helper import config, gate_rainfall, load_config, load_device_config, time_stamp_fnamer
from utils.logging import append_csv, save_csv


def test_load_config():
    cfg = load_config("config.yaml")
    assert isinstance(cfg, dict)
    for key in ("sampling_rate", "sample_duration_sec", "infer_interval_sec", "seq_len",
                "infer_model_name", "field_deployed", "db_write_interval_min"):
        assert key in cfg, key
    assert isinstance(cfg["record_hours"], int)


def test_seq_len_fits_in_inference_window():
    assert config["seq_len"] <= config["infer_interval_sec"] * config["sampling_rate"]


def test_load_device_config():
    cfg = load_device_config()
    for device in ("acoustic", "mechanical"):
        assert cfg[device]["communication"].upper() in ("LORAWAN", "WIFI", "INFLUXDB")
        assert {"dev_addr", "nwk_skey", "app_skey"} <= set(cfg[device]["lorawan"])


@pytest.mark.parametrize(
    "tstamp, expected",
    [
        (datetime(2023, 11, 6, 16, 13, 11, 11224), "2023_11_06_16_13_11_011224"),
        (datetime(2023, 11, 6, 16, 13, 11), "2023_11_06_16_13_11_000000"),
    ],
)
def test_time_stamp_fnamer(tstamp, expected):
    assert time_stamp_fnamer(tstamp) == expected
    # must round-trip with the format used by the preprocessing scripts
    assert datetime.strptime(expected, "%Y_%m_%d_%H_%M_%S_%f") == tstamp


def test_create_folder(tmp_path):
    target = tmp_path / "a" / "b"
    create_folder(target)
    assert target.is_dir()


@pytest.mark.parametrize(
    "rain, moisture, expected",
    [
        (1.0, 10000, 1.0),   # wet and above threshold
        (0.5, 10000, 0.0),   # below rain threshold
        (1.0, 20000, 0.0),   # dry plate -> false positive
        (1.0, 0, 1.0),       # a reading of 0 is valid, not "missing"
        (1.0, None, 1.0),    # moisture sensor unavailable
    ],
)
def test_gate_rainfall(rain, moisture, expected):
    assert gate_rainfall(rain, moisture, min_threshold=0.6, moisture_threshold=16000) == expected


def test_save_csv_time_format(tmp_path):
    save_csv(datetime(2024, 11, 4, 6, 0, 0), 0.2, "davis_label.csv", tmp_path)
    save_csv(datetime(2024, 11, 4, 6, 3, 0, 5), 0.0, "davis_label.csv", tmp_path)
    with open(tmp_path / "davis_label.csv") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["time", "rainfall"]
    assert len(rows) == 3
    for row in rows[1:]:
        datetime.strptime(row[0], "%Y-%m-%d %H:%M:%S.%f")


def test_append_csv_writes_header_once(tmp_path):
    file_path = tmp_path / "x.csv"
    append_csv(file_path, ["a", "b"], [1, 2])
    append_csv(file_path, ["a", "b"], [3, 4])
    assert file_path.read_text().splitlines() == ["a,b", "1,2", "3,4"]
