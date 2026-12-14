"""
End-to-end run of the CLI on a small synthetic session:
prepare -> train -> evaluate -> infer -> compare with labels -> benchmark.
"""
import json

import pandas as pd
import pytest
import yaml

pytest.importorskip("librosa")
pytest.importorskip("keras")

from raingauge.cli import main  # noqa: E402

pytestmark = pytest.mark.integration


@pytest.fixture
def run_cli(cfg, tmp_path):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(yaml.safe_dump(cfg))

    def run(*args):
        assert main(["--config", str(cfg_file), *map(str, args)]) == 0
    return run


def test_full_pipeline(run_cli, session, tmp_path):
    sdir, _, rain = session
    ds = tmp_path / "ds"
    run_cli("prepare", "--session", sdir, "--out", ds)
    assert len(pd.read_csv(ds / "index.csv")) == len(rain)

    run_dir = tmp_path / "run"
    run_cli("train", "--dataset", ds, "--feature", "mfcc", "--epochs", 2, "--run-dir", run_dir)
    for f in ("run.json", "model.weights.h5", "history.csv", "loss.png", "train.csv", "test.csv",
              "predictions.csv", "metrics.json", "scatter.png", "model.tflite", "efficiency.json"):
        assert (run_dir / f).exists(), f
    meta = json.loads((run_dir / "run.json").read_text())
    assert meta["feature"] == "mfcc" and meta["model"] == "lstm" and meta["best_epoch"] in (1, 2)
    test_ids = set(pd.read_csv(run_dir / "test.csv")["time"])
    assert test_ids.isdisjoint(pd.read_csv(run_dir / "train.csv")["time"])
    assert json.loads((run_dir / "metrics.json").read_text())["n"] == len(test_ids)

    # evaluate on a whole dataset
    run_cli("evaluate", "--run", run_dir, "--dataset", ds, "--out", tmp_path / "eval")
    assert json.loads((tmp_path / "eval" / "metrics.json").read_text())["n"] == len(rain)

    # offline test inference, then compare the estimates with the Davis labels
    est_csv = tmp_path / "estimates.csv"
    run_cli("infer", "--audio-dir", sdir / "wav", "--run", run_dir, "--out", est_csv)
    est = pd.read_csv(est_csv)
    assert list(est.columns) == ["time", "rainfall_estimate"] and len(est) == len(rain)
    assert (est["rainfall_estimate"] >= 0).all()
    run_cli("evaluate", "--estimates", est_csv, "--labels", sdir / "davis_label.csv",
            "--out", tmp_path / "cmp")
    assert json.loads((tmp_path / "cmp" / "comparison_metrics.json").read_text())["n"] == len(rain)


def test_benchmark_records_failures(run_cli, cfg, session, tmp_path):
    sdir, _, _ = session
    ds = tmp_path / "ds"
    run_cli("prepare", "--session", sdir, "--out", ds)
    out = tmp_path / "bench"
    # cnn_lstm cannot take this tiny STFT -> recorded as an error, others still run
    run_cli("--set", "benchmark.experiments=[{name: a, feature: stft, model: lstm},"
            "{name: b, feature: logmel, model: ds_cnn}, {name: c, feature: stft, model: cnn_lstm}]",
            "benchmark", "--dataset", ds, "--epochs", 1, "--out", out)
    summary = pd.read_csv(out / "summary.csv")
    assert set(summary["name"]) == {"a", "b", "c"} and summary["name"].iloc[-1] == "c"  # failures last
    failed = summary.set_index("name").loc["c"]
    assert "cnn_lstm needs inputs" in failed["error"]
    assert summary.set_index("name").loc[["a", "b"], "mae"].notna().all()
    assert (out / "summary.md").exists() and (out / "a" / "metrics.json").exists()
    ok = summary.set_index("name").loc[["a", "b"]]
    assert (ok["params"] > 0).all() and (ok["tflite_kb"] > 0).all() and (ok["tflite_ms"] > 0).all()
