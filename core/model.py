import logging
from pathlib import Path
from typing import Optional, Sequence

import librosa
import numpy as np
from keras.layers import LSTM, Conv2D, Dense, Input, MaxPooling2D, Reshape
from keras.models import Sequential

from utils.dir import get_model_dir
from utils.helper import config

logger = logging.getLogger(__name__)


class RainfallEstimator:
    """
    CNN + LSTM regressor that estimates rainfall (mm) from the magnitude STFT
    of ``seq_len`` audio samples (171 s @ 8 kHz -> 1025 x 2672 spectrogram).
    """

    INPUT_SHAPE = (1025, 2672, 1)

    def __init__(self, weight_file: Optional[str] = None, seq_len: Optional[int] = None,
                 sampling_rate: Optional[int] = None):
        self.seq_len = int(seq_len or config["seq_len"])
        self.sampling_rate = int(sampling_rate or config["sampling_rate"])
        self.model = self.load_model(weight_file or config["infer_model_name"])

    def load_model(self, weight_file: str):
        """
        Build the network and load trained weights. Relative names are
        resolved against the ``model/`` directory.
        """
        weight_path = Path(weight_file)
        if not weight_path.is_absolute():
            weight_path = get_model_dir() / weight_path
        if not weight_path.exists():
            raise FileNotFoundError(f"Model weights not found: {weight_path}")

        model = self.lstm_withcnn()
        model.load_weights(str(weight_path))
        logger.info("Loaded model weights from %s", weight_path)
        return model

    @classmethod
    def lstm_withcnn(cls):
        """
        Create the LSTM model with Conv and Dense blocks (same as training).
        """
        model = Sequential()
        model.add(Input(cls.INPUT_SHAPE))
        model.add(Conv2D(64, kernel_size=(8, 8), activation="relu"))
        model.add(MaxPooling2D(pool_size=(8, 8)))
        model.add(Conv2D(32, kernel_size=(4, 4), activation="relu"))
        model.add(MaxPooling2D(pool_size=(4, 4)))
        model.add(Conv2D(16, kernel_size=(2, 2), activation="relu"))
        model.add(MaxPooling2D(pool_size=(2, 2)))
        model.add(Reshape((1, -1)))
        model.add(LSTM(20))
        model.add(Dense(32))
        model.add(Dense(16))
        model.add(Dense(1))
        return model

    def combine_audios(self, file_paths: Sequence[str]) -> np.ndarray:
        """
        Load and concatenate audio files in the given (chronological) order.
        """
        segments = [librosa.load(fp, sr=self.sampling_rate)[0] for fp in file_paths]
        if not segments:
            return np.array([], dtype=np.float32)
        return np.concatenate(segments)

    def prepare_input(self, audio: np.ndarray) -> np.ndarray:
        """
        Fit audio to exactly ``seq_len`` samples. Like the training data, the
        most recent ``seq_len`` samples of the window are used; short input is
        zero-padded at the start.
        """
        audio = np.asarray(audio, dtype=np.float32).ravel()
        if len(audio) >= self.seq_len:
            return audio[-self.seq_len :]
        logger.warning("Audio has %d samples, padding to %d", len(audio), self.seq_len)
        return np.pad(audio, (self.seq_len - len(audio), 0))

    @staticmethod
    def extract_stft(raw_data: np.ndarray) -> np.ndarray:
        """
        Magnitude STFT shaped (1, freq, time, 1) for the model.
        """
        stft_sample = np.abs(librosa.stft(raw_data))
        return stft_sample[np.newaxis, :, :, np.newaxis]

    def estimate_rainfall(self, audio: np.ndarray) -> float:
        """
        Estimate rainfall (mm) for one window of float32 audio samples.
        Negative predictions are clipped to 0.
        """
        stft_sample = self.extract_stft(self.prepare_input(audio))
        y_pred = float(self.model.predict(stft_sample, verbose=0)[0][0])
        return max(0.0, y_pred)

    def estimate_rainfall_from_files(self, file_paths: Sequence[str]) -> float:
        """
        Estimate rainfall from a list of chronologically ordered wav files.
        """
        return self.estimate_rainfall(self.combine_audios(file_paths))
