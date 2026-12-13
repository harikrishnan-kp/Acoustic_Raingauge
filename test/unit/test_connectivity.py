import subprocess
from unittest.mock import MagicMock, patch

import pytest

from utils.connectivity import Connectivity


def _device_config(communication="LORAWAN"):
    return {
        "acoustic": {
            "name": "test",
            "location": "lab",
            "communication": communication,
            "lorawan": {"dev_addr": "26011234", "nwk_skey": "00" * 16, "app_skey": "11" * 16, "use_led": 0},
            "influxdb": {"url": "http://x", "org": "o", "bucket": "b", "token": "t"},
        }
    }


@patch("utils.connectivity.subprocess.run")
def test_send_to_chirpstack_command(mock_run):
    mock_run.return_value = MagicMock(returncode=0)
    conn = Connectivity("acoustic", _device_config())

    assert conn.send_data(1.234, 17.2, None, 1.5, 2.2) is True

    cmd = mock_run.call_args.args[0]
    assert cmd[1:4] == ["26011234", "00" * 16, "11" * 16]
    assert cmd[4:] == ["1.23", "17.20", "0.00", "1.50", "2.20", "0"]


@patch("utils.connectivity.subprocess.run")
def test_send_to_chirpstack_retries_then_gives_up(mock_run):
    mock_run.side_effect = [
        MagicMock(returncode=1, stderr=b"err"),
        subprocess.TimeoutExpired("ttn-abp-send", 60),
        MagicMock(returncode=1, stderr=b"err"),
    ]
    conn = Connectivity("acoustic", _device_config())

    assert conn.send_data(0.0) is False
    assert mock_run.call_count == Connectivity.LORA_RETRIES


@patch("utils.connectivity.subprocess.run", side_effect=FileNotFoundError("missing"))
def test_send_to_chirpstack_missing_binary(mock_run):
    conn = Connectivity("acoustic", _device_config())
    assert conn.send_data(0.0) is False
    assert mock_run.call_count == 1


def test_unknown_communication():
    with pytest.raises(ValueError):
        Connectivity("acoustic", _device_config("CARRIER_PIGEON"))
