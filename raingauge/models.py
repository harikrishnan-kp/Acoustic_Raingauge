"""Model architectures. Every builder takes the (feature, time, 1) input shape."""
from __future__ import annotations

from typing import Callable, Dict, Tuple


def _cnn_out_side(n: int) -> int:
    """Returns the size of one spatial axis after the cnn_lstm conv/pool stack.

    Args:
        n: Input size along the axis.

    Returns:
        Output size; less than 1 means the input is too small.
    """
    for kernel, pool in ((8, 8), (4, 4), (2, 2)):
        n = (n - kernel + 1) // pool
    return n


def cnn_lstm(input_shape: Tuple[int, int, int]):
    """Builds the original CNN + LSTM regressor (seq_stft_enc3).

    The layer order must stay the same so older ``.hdf5`` weight files still
    load. Needs a large input such as the STFT (1025 x 2672).

    Args:
        input_shape: (feature, time, 1) input shape.

    Returns:
        An uncompiled ``keras.Sequential`` model with one output.

    Raises:
        ValueError: If either side of the input is smaller than 127.
    """
    from keras.layers import LSTM, Conv2D, Dense, Input, MaxPooling2D, Reshape
    from keras.models import Sequential

    if min(_cnn_out_side(n) for n in input_shape[:2]) < 1:
        raise ValueError(
            f"cnn_lstm needs inputs of at least 127 x 127, got {tuple(input_shape[:2])}; "
            "use the 'lstm' model for small features such as mfcc or chroma"
        )
    model = Sequential(name="cnn_lstm")
    model.add(Input(input_shape))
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


def lstm(input_shape: Tuple[int, int, int]):
    """Builds an LSTM over the time axis of the feature; works for any feature size.

    Args:
        input_shape: (feature, time, 1) input shape.

    Returns:
        An uncompiled ``keras.Sequential`` model with one output.
    """
    from keras.layers import LSTM, Dense, Input, Permute, Reshape
    from keras.models import Sequential

    n_feat, n_time = input_shape[0], input_shape[1]
    model = Sequential(name="lstm")
    model.add(Input(input_shape))
    model.add(Reshape((n_feat, n_time)))
    model.add(Permute((2, 1)))  # -> (time, feature)
    model.add(LSTM(64))
    model.add(Dense(32, activation="relu"))
    model.add(Dense(1))
    return model


MODELS: Dict[str, Callable] = {"cnn_lstm": cnn_lstm, "lstm": lstm}


def build_model(name: str, input_shape: Tuple[int, int, int]):
    """Builds a model by name.

    Args:
        name: Key of :data:`MODELS`.
        input_shape: (feature, time, 1) input shape.

    Returns:
        An uncompiled Keras model.

    Raises:
        ValueError: If the name is unknown or the input does not fit the model.
    """
    try:
        builder = MODELS[name]
    except KeyError:
        raise ValueError(f"Unknown model '{name}', choose from {sorted(MODELS)}") from None
    return builder(tuple(input_shape))
