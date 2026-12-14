import math

import numpy as np
import pytest

pytest.importorskip("sklearn")

from raingauge.evaluate import compare_with_labels, regression_metrics  # noqa: E402


def test_perfect_prediction():
    y = [0.0, 0.2, 0.4, 1.0]
    m = regression_metrics(y, y)
    assert m["mae"] == 0 and m["rmse"] == 0 and m["r2"] == 1
    assert m["pearson"] == pytest.approx(1) and m["mape_rain_pct"] == 0
    assert m["n"] == 4 and m["n_rain"] == 3


def test_mape_only_counts_rain_windows():
    m = regression_metrics([0.0, 1.0, 2.0], [0.5, 1.5, 1.0])
    assert m["mape_rain_pct"] == pytest.approx(50.0)
    assert m["total_error_pct"] == pytest.approx(0.0)
    assert m["mae"] == pytest.approx(2 / 3)


def test_constant_inputs_give_nan_correlation():
    m = regression_metrics([0.0, 0.0], [0.1, 0.1])
    assert math.isnan(m["pearson"]) and math.isnan(m["mape_rain_pct"]) and math.isnan(m["total_error_pct"])


def test_compare_with_labels_matches_nearest(tmp_path):
    est = tmp_path / "estimates.csv"
    est.write_text("time,rainfall_estimate\n"
                   "2024-01-01 00:03:05.0,0.3\n2024-01-01 00:06:02.0,0.0\n2024-01-01 02:00:00.0,9\n")
    labels = tmp_path / "davis_label.csv"
    labels.write_text("time,rainfall\n2024-01-01 00:03:00.0,0.2\n2024-01-01 00:06:00.0,0.0\n")
    m = compare_with_labels(est, labels, tolerance_sec=60)
    assert m["n"] == 2   # the 02:00 estimate has no label nearby
    assert m["mae"] == pytest.approx(0.05)
    assert (tmp_path / "comparison.csv").exists() and (tmp_path / "comparison.png").exists()
