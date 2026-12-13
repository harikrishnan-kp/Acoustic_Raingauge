import numpy as np
import pytest

pytest.importorskip("librosa")
pytest.importorskip("keras")

from core.model import RainfallEstimator  # noqa: E402


@pytest.fixture
def estimator():
    """Estimator with randomly initialised weights (no weight file needed)."""
    est = RainfallEstimator.__new__(RainfallEstimator)
    est.seq_len = 1368000
    est.sampling_rate = 8000
    est.model = RainfallEstimator.lstm_withcnn()
    return est


def test_model_output_shape():
    model = RainfallEstimator.lstm_withcnn()
    assert model.output_shape == (None, 1)


def test_prepare_input_crops_to_most_recent(estimator):
    audio = np.arange(estimator.seq_len + 10, dtype=np.float32)
    out = estimator.prepare_input(audio)
    assert len(out) == estimator.seq_len
    assert out[0] == 10


def test_prepare_input_pads_short_audio(estimator):
    out = estimator.prepare_input(np.ones(100, dtype=np.float32))
    assert len(out) == estimator.seq_len
    assert out[0] == 0 and out[-1] == 1


def test_stft_matches_model_input(estimator):
    stft = estimator.extract_stft(estimator.prepare_input(np.zeros(10, dtype=np.float32)))
    assert stft.shape == (1, *RainfallEstimator.INPUT_SHAPE)


def test_estimate_rainfall_is_non_negative_float(estimator):
    rng = np.random.default_rng(0)
    rain = estimator.estimate_rainfall(rng.uniform(-0.1, 0.1, 180 * 8000).astype(np.float32))
    assert isinstance(rain, float)
    assert rain >= 0.0


def test_missing_weights_raise(tmp_path):
    with pytest.raises(FileNotFoundError):
        RainfallEstimator(weight_file=str(tmp_path / "nope.hdf5"))
