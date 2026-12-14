"""Model architectures. Every builder takes the (feature, time, 1) input shape.

``cnn_lstm`` and ``lstm`` are the original baselines. The other models are
small (10k-35k parameters) designs for battery-powered edge devices; they
start with a BatchNormalization layer that learns the input scaling, so they
work directly on log-mel (dB) features.
"""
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


# --------------------------------------------------------------- edge models
def _conv_bn_relu(x, filters: int, kernel=(3, 3), strides=(1, 1)):
    """Applies Conv2D (no bias) + BatchNormalization + ReLU.

    Args:
        x: Input tensor (batch, freq, time, channels).
        filters: Output channels.
        kernel: Kernel size.
        strides: Strides.

    Returns:
        The output tensor.
    """
    from keras import layers

    x = layers.Conv2D(filters, kernel, strides=strides, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    return layers.ReLU()(x)


def _ds_block(x, filters: int, strides=(1, 1)):
    """Applies a depthwise-separable block: depthwise 3x3 + pointwise 1x1, each with BN + ReLU.

    Args:
        x: Input tensor (batch, freq, time, channels).
        filters: Output channels of the pointwise convolution.
        strides: Strides of the depthwise convolution.

    Returns:
        The output tensor.
    """
    from keras import layers

    x = layers.DepthwiseConv2D((3, 3), strides=strides, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    return _conv_bn_relu(x, filters, kernel=(1, 1))


def _ds_trunk(inputs, filters: int = 64, blocks: int = 4):
    """Builds the shared DS-CNN feature extractor.

    A strided 3x3 convolution is followed by ``blocks`` depthwise-separable
    blocks; the first block downsamples again, so the time and frequency
    resolution is reduced 4x before most of the compute.

    Args:
        inputs: Model input tensor (batch, freq, time, 1).
        filters: Channels in every block.
        blocks: Number of depthwise-separable blocks.

    Returns:
        Feature map tensor (batch, freq / 4, time / 4, filters).
    """
    from keras import layers

    x = layers.BatchNormalization()(inputs)
    x = _conv_bn_relu(x, filters, strides=(2, 2))
    for i in range(blocks):
        x = _ds_block(x, filters, strides=(2, 2) if i == 0 else (1, 1))
    return x


def ds_cnn(input_shape: Tuple[int, int, int]):
    """Builds a depthwise-separable CNN (DS-CNN, as used for keyword spotting).

    Fully convolutional with global average pooling, so it converts cleanly
    to int8 TFLite / TFLite Micro. About 20k parameters.

    Args:
        input_shape: (feature, time, 1) input shape.

    Returns:
        An uncompiled ``keras.Model`` with one output.
    """
    import keras
    from keras import layers

    inputs = keras.Input(input_shape)
    x = _ds_trunk(inputs)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    return keras.Model(inputs, layers.Dense(1)(x), name="ds_cnn")


def ds_cnn_attn(input_shape: Tuple[int, int, int]):
    """Builds a DS-CNN with attention pooling over time.

    The feature map is averaged over frequency, a dense layer scores each
    time step, and the softmax-weighted sum replaces average pooling, so the
    model can focus on moments with drop impacts. About 20k parameters.

    Args:
        input_shape: (feature, time, 1) input shape.

    Returns:
        An uncompiled ``keras.Model`` with one output.
    """
    import keras
    from keras import layers

    inputs = keras.Input(input_shape)
    x = _ds_trunk(inputs)
    x = layers.AveragePooling2D((x.shape[1], 1))(x)                 # (1, time, ch)
    seq = layers.Reshape((x.shape[2], x.shape[3]))(x)               # (time, ch)
    scores = layers.Dense(1)(seq)                                   # (time, 1)
    weights = layers.Softmax(axis=1)(scores)
    pooled = layers.Flatten()(layers.Dot(axes=1)([weights, seq]))   # (ch,)
    pooled = layers.Dropout(0.2)(pooled)
    return keras.Model(inputs, layers.Dense(1)(pooled), name="ds_cnn_attn")


def tcn(input_shape: Tuple[int, int, int], filters: int = 32, dilations=(1, 2, 4, 8, 16)):
    """Builds a temporal convolutional network over time, with mel bands as channels.

    Residual blocks of two causal dilated Conv1D layers give a receptive field
    of about 125 frames. Because the convolutions are causal, the network can
    be run on streaming audio. About 33k parameters with 64 mel bands.

    Args:
        input_shape: (feature, time, 1) input shape.
        filters: Channels in every block.
        dilations: Dilation rate of each residual block.

    Returns:
        An uncompiled ``keras.Model`` with one output.
    """
    import keras
    from keras import layers

    n_feat, n_time = input_shape[0], input_shape[1]
    inputs = keras.Input(input_shape)
    x = layers.Reshape((n_feat, n_time))(inputs)
    x = layers.Permute((2, 1))(x)                     # (time, feature)
    x = layers.BatchNormalization()(x)
    x = layers.Conv1D(filters, 1)(x)
    for d in dilations:
        y = layers.Conv1D(filters, 3, dilation_rate=d, padding="causal", use_bias=False)(x)
        y = layers.ReLU()(layers.BatchNormalization()(y))
        y = layers.Conv1D(filters, 3, dilation_rate=d, padding="causal", use_bias=False)(y)
        y = layers.BatchNormalization()(y)
        x = layers.ReLU()(layers.Add()([x, y]))
    x = layers.GlobalAveragePooling1D()(x)
    return keras.Model(inputs, layers.Dense(1)(x), name="tcn")


def crnn_small(input_shape: Tuple[int, int, int], filters=(16, 32, 32), gru_units: int = 32):
    """Builds a small convolutional-recurrent network.

    Conv blocks shrink the frequency axis (and the time axis 4x); a GRU then
    runs over the remaining time steps. This fixes the weakness of
    ``cnn_lstm``, whose LSTM sees a single time step. About 25k parameters.
    The GRU makes int8 conversion harder than for the conv-only models.

    Args:
        input_shape: (feature, time, 1) input shape.
        filters: Channels of the three conv blocks.
        gru_units: GRU state size.

    Returns:
        An uncompiled ``keras.Model`` with one output.
    """
    import keras
    from keras import layers

    n_feat = input_shape[0]
    inputs = keras.Input(input_shape)
    x = layers.BatchNormalization()(inputs)
    for i, f in enumerate(filters):
        x = _conv_bn_relu(x, f)
        pool_f = min(4 if i < 2 else 2, n_feat)
        n_feat = max(1, n_feat // pool_f)
        x = layers.MaxPooling2D((pool_f, 2 if i < 2 else 1), padding="same")(x)
    x = layers.Permute((2, 1, 3))(x)                     # (time, freq, ch)
    x = layers.Reshape((-1, x.shape[2] * x.shape[3]))(x)  # (time, freq * ch)
    x = layers.GRU(gru_units)(x)
    return keras.Model(inputs, layers.Dense(1)(x), name="crnn_small")


def segment_cnn(input_shape: Tuple[int, int, int], segments: int = 32):
    """Builds a segment model: one tiny shared CNN per segment, averaged.

    The time axis is split into ``segments`` equal parts (about 5 s each for
    171 s of audio); a small CNN predicts the rain intensity of each segment
    and the window estimate is their mean. Rainfall adds up over time, and on
    a device each segment can be scored as soon as it is recorded. About 4k
    parameters.

    Args:
        input_shape: (feature, time, 1) input shape.
        segments: Number of segments; capped at the number of time frames.

    Returns:
        An uncompiled ``keras.Model`` with one output.
    """
    import keras
    from keras import layers

    n_feat, n_time = input_shape[0], input_shape[1]
    segments = max(1, min(segments, n_time))
    seg_len = n_time // segments

    seg_in = keras.Input((n_feat, seg_len, 1))
    s = _conv_bn_relu(seg_in, 16, strides=(2, 2))
    s = _ds_block(s, 32, strides=(2, 2))
    s = _ds_block(s, 32)
    s = layers.GlobalAveragePooling2D()(s)
    s = layers.Dense(16, activation="relu")(s)
    segment_net = keras.Model(seg_in, layers.Dense(1)(s), name="segment_net")

    inputs = keras.Input(input_shape)
    x = layers.BatchNormalization()(inputs)
    x = layers.Cropping2D(((0, 0), (0, n_time - segments * seg_len)))(x)
    x = layers.Reshape((n_feat, segments, seg_len))(x)
    x = layers.Permute((2, 1, 3))(x)                        # (segment, freq, frames)
    x = layers.Reshape((segments, n_feat, seg_len, 1))(x)
    x = layers.TimeDistributed(segment_net)(x)              # (segment, 1)
    x = layers.GlobalAveragePooling1D()(x)
    return keras.Model(inputs, x, name="segment_cnn")


MODELS: Dict[str, Callable] = {
    "cnn_lstm": cnn_lstm,
    "lstm": lstm,
    "ds_cnn": ds_cnn,
    "ds_cnn_attn": ds_cnn_attn,
    "tcn": tcn,
    "crnn_small": crnn_small,
    "segment_cnn": segment_cnn,
}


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
