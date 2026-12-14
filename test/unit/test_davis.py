import csv
from datetime import datetime
from types import SimpleNamespace

from raingauge.davis import DavisRainGauge


class FakeGPIO(SimpleNamespace):
    BCM, IN, PUD_OFF, RISING = "BCM", "IN", "PUD_OFF", "RISING"

    def __init__(self):
        super().__init__(calls=[])

    def __getattr__(self, name):
        return lambda *a, **k: self.calls.append((name, a, k))


def gauge(tmp_path, **kw):
    return DavisRainGauge(tmp_path / "davis_label.csv", gpio=FakeGPIO(), **kw)


def test_registers_interrupt(tmp_path):
    g = gauge(tmp_path, pin=13)
    names = [c[0] for c in g.gpio.calls]
    assert names == ["setmode", "setup", "add_event_detect"]
    assert g.gpio.calls[2][2]["callback"] == g.bucket_tipped


def test_tips_to_mm_and_reset(tmp_path):
    g = gauge(tmp_path)
    for _ in range(3):
        g.bucket_tipped()
    assert g.read_and_reset() == 0.6
    assert g.read_and_reset() == 0.0


def test_too_many_tips_are_noise(tmp_path):
    g = gauge(tmp_path, max_tips_per_interval=5)
    for _ in range(6):
        g.bucket_tipped()
    assert g.read_and_reset() == 0.0


def test_log_interval_writes_label_csv(tmp_path):
    g = gauge(tmp_path)
    g.bucket_tipped()
    g.log_interval(datetime(2024, 11, 4, 6, 3))
    g.log_interval(datetime(2024, 11, 4, 6, 6))
    rows = list(csv.reader(open(tmp_path / "davis_label.csv")))
    assert rows == [["time", "rainfall"], ["2024-11-04 06:03:00.000000", "0.2"],
                    ["2024-11-04 06:06:00.000000", "0.0"]]


def test_run_stops_and_cleans_up(tmp_path):
    g = gauge(tmp_path, interval_sec=3600)
    g.stop()
    g.run()
    assert [c[0] for c in g.gpio.calls][-2:] == ["remove_event_detect", "cleanup"]
