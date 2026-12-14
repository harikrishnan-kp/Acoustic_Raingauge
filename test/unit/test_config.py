from datetime import datetime

import pytest

from raingauge.config import (REPO_ROOT, load_config, merged, parse_timestamp_name, resolve,
                              set_by_path, timestamp_name)
from raingauge.logs import append_csv


def test_default_config_has_all_sections():
    cfg = load_config()
    for section in ("paths", "audio", "collect", "dataset", "features", "train", "infer", "benchmark"):
        assert section in cfg, section
    assert cfg["dataset"]["seq_len"] <= cfg["window_sec"] * cfg["audio"]["sampling_rate"]


def test_overrides_are_parsed_as_yaml():
    cfg = load_config(overrides=["train.epochs=5", "train.zero_ratio=null", "new.key=abc"])
    assert cfg["train"]["epochs"] == 5
    assert cfg["train"]["zero_ratio"] is None
    assert cfg["new"]["key"] == "abc"


def test_bad_override():
    with pytest.raises(ValueError):
        set_by_path({}, "no_equals_sign")
    with pytest.raises(ValueError):
        set_by_path({"a": 1}, "a.b=2")


def test_merged_ignores_none_and_copies():
    cfg = {"train": {"epochs": 1, "model": "lstm"}}
    out = merged(cfg, "train", epochs=3, model=None)
    assert out["train"] == {"epochs": 3, "model": "lstm"}
    assert cfg["train"]["epochs"] == 1


def test_resolve_relative_to_repo(tmp_path):
    assert resolve("runs") == REPO_ROOT / "runs"
    assert resolve(tmp_path) == tmp_path


@pytest.mark.parametrize("t", [datetime(2023, 11, 6, 16, 13, 11, 11224), datetime(2023, 11, 6, 16, 13, 11)])
def test_timestamp_name_round_trip(t):
    name = timestamp_name(t)
    assert parse_timestamp_name(name + ".wav") == t


def test_parse_timestamp_without_microseconds():
    assert parse_timestamp_name("2023_11_06_16_13_11.wav") == datetime(2023, 11, 6, 16, 13, 11)


def test_append_csv_writes_header_once(tmp_path):
    f = tmp_path / "x.csv"
    append_csv(f, ["a", "b"], [1, 2])
    append_csv(f, ["a", "b"], [3, 4])
    assert f.read_text().splitlines() == ["a,b", "1,2", "3,4"]
