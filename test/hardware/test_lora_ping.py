"""
LoRaWAN uplink test using the "acoustic" device keys from config/cfg.json
(or cfg.local.json).

Run once as a test:      pytest -m hardware test/hardware/test_lora_ping.py
Ping every 10 seconds:   python3 test/hardware/test_lora_ping.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root

from time import sleep

import pytest

from utils.connectivity import Connectivity

TEST_VALUES = dict(rain=3.14, solar_V=17.3, battery_V=18.7, solar_I=2.3, battery_I=1.3)


def send_test_data() -> bool:
    connectivity = Connectivity("acoustic")
    if connectivity.communication != "LORAWAN":
        pytest.skip("acoustic device is not configured for LORAWAN")
    return connectivity.send_data(**TEST_VALUES)


@pytest.mark.hardware
def test_lora_uplink():
    assert send_test_data(), "ttn-abp-send did not complete successfully"


if __name__ == "__main__":
    while True:
        print("sent" if send_test_data() else "failed")
        sleep(10)
