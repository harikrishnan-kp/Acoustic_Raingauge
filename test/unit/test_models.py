import numpy as np
import pytest

pytest.importorskip("librosa")
pytest.importorskip("keras")

from raingauge import features  # noqa: E402
from raingauge.estimator import RainfallEstimator  # noqa: E402
from raingauge.models import build_model  # noqa: E402

FULL_STFT = (1025, 2672, 1)  # 171 s @ 8 kHz


def test_stft_shape_matches_original_model_input():
    assert features.feature_shape("stft", 1368000, 8000) == FULL_STFT


@pytest.mark.parametrize("name, rows", [("stft", 1025), ("mfcc", 13), ("chroma", 12)])
def test_feature_shapes(name, rows):
    out = features.extract(name, np.random.default_rng(0).normal(size=4000), 8000)
    assert out.shape[0] == rows and out.shape[-1] == 1 and out.dtype == np.float32


def test_feature_params_are_used():
    assert features.feature_shape("mfcc", 4000, 8000, {"n_mfcc": 20})[0] == 20


def test_unknown_names():
    with pytest.raises(ValueError):
        features.get_feature("nope")
    with pytest.raises(ValueError):
        build_model("nope", (10, 10, 1))


def test_original_cnn_lstm_architecture():
    model = build_model("cnn_lstm", FULL_STFT)
    assert model.output_shape == (None, 1)
    assert [type(l).__name__ for l in model.layers].count("Conv2D") == 3


def test_cnn_lstm_rejects_small_inputs():
    with pytest.raises(ValueError, match="lstm"):
        build_model("cnn_lstm", (13, 2672, 1))


@pytest.mark.parametrize("shape", [(13, 50, 1), (1025, 49, 1)])
def test_lstm_model_any_feature(shape):
    assert build_model("lstm", shape).output_shape == (None, 1)


def test_estimator_weights_round_trip(tmp_path):
    est = RainfallEstimator(None, "mfcc", "lstm", seq_len=4000, sampling_rate=1000)
    audio = np.random.default_rng(0).normal(0, 0.1, 5000).astype(np.float32)
    w = tmp_path / "model.weights.h5"
    est.model.save_weights(str(w))
    again = RainfallEstimator(w, "mfcc", "lstm", seq_len=4000, sampling_rate=1000)
    x = est.featurize(audio)[np.newaxis]
    np.testing.assert_allclose(est.predict(x), again.predict(x), rtol=1e-5)
    assert again.estimate(audio) >= 0.0


def test_prepare_input_crops_and_pads():
    est = RainfallEstimator(None, "mfcc", "lstm", seq_len=4000, sampling_rate=1000)
    out = est.prepare_input(np.arange(4010, dtype=np.float32))
    assert len(out) == 4000 and out[0] == 10
    out = est.prepare_input(np.ones(10, dtype=np.float32))
    assert len(out) == 4000 and out[0] == 0 and out[-1] == 1


def test_missing_weights_raise(tmp_path):
    with pytest.raises(FileNotFoundError):
        RainfallEstimator(tmp_path / "nope.h5", "mfcc", "lstm", seq_len=4000, sampling_rate=1000)


EDGE_MODELS = ["ds_cnn", "ds_cnn_attn", "tcn", "crnn_small", "segment_cnn"]
LOGMEL = (64, 1336, 1)  # 171 s @ 8 kHz, hop 1024


def test_logmel_shape_and_absolute_level():
    assert features.feature_shape("logmel", 1368000, 8000, {"n_mels": 64, "hop_length": 1024}) == LOGMEL
    rng = np.random.default_rng(0)
    quiet = features.extract("logmel", rng.normal(0, 0.01, 8000), 8000)
    loud = features.extract("logmel", rng.normal(0, 0.1, 8000), 8000)
    assert loud.mean() - quiet.mean() == pytest.approx(20, abs=1)  # 10x amplitude = +20 dB


@pytest.mark.parametrize("name", EDGE_MODELS)
def test_edge_models_are_small(name):
    model = build_model(name, LOGMEL)
    assert model.output_shape == (None, 1)
    assert model.count_params() < 50_000


@pytest.mark.parametrize("name", EDGE_MODELS)
@pytest.mark.parametrize("shape", [(13, 50, 1), (12, 7, 1)])
def test_edge_models_accept_small_features(name, shape):
    out = build_model(name, shape)(np.zeros((2, *shape), np.float32))
    assert tuple(out.shape) == (2, 1)


@pytest.mark.parametrize("name", EDGE_MODELS + ["lstm"])
def test_tflite_export_matches_keras(name, tmp_path):
    pytest.importorskip("tensorflow")
    from raingauge.edge import export_tflite, tflite_latency_ms, tflite_predict

    shape = (16, 64, 1)
    model = build_model(name, shape)
    x = np.random.default_rng(0).normal(size=(1, *shape)).astype(np.float32)
    path = export_tflite(model, tmp_path / "m.tflite", quantize=False)
    assert tflite_predict(path, x) == pytest.approx(float(model(x)[0, 0]), rel=1e-3, abs=1e-4)
    assert tflite_latency_ms(path, repeats=2) > 0
