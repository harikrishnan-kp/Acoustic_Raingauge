"""Edge-device efficiency: TFLite export, model size and latency.

Latencies are measured on the machine running the code (single thread) and
are meant for comparing models; measure on the target device for absolute
numbers.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np

from . import features
from .config import resolve

logger = logging.getLogger(__name__)

TFLITE_FILE = "model.tflite"
EFFICIENCY_FILE = "efficiency.json"


def export_tflite(model, path: Path, quantize: bool = True) -> Path:
    """Exports a Keras model to a TFLite (LiteRT) file with batch size 1.

    Args:
        model: Keras model.
        path: Destination ``.tflite`` file.
        quantize: Apply dynamic-range quantization (int8 weights, float
            activations). Weight tensors with fewer than 1024 values stay
            float.

    Returns:
        The written path.
    """
    import tensorflow as tf

    kwargs = {"optimizations": [tf.lite.Optimize.DEFAULT]} if quantize else {}
    model.export(str(path), format="litert", verbose=False,
                 input_signature=[tf.TensorSpec((1, *model.input_shape[1:]), tf.float32)], **kwargs)
    return Path(path)


def _interpreter(path: Path, threads: int):
    """Creates a TFLite interpreter, preferring the LiteRT package.

    Args:
        path: ``.tflite`` file.
        threads: Number of CPU threads.

    Returns:
        An interpreter with tensors allocated.
    """
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        from tensorflow.lite import Interpreter
    interp = Interpreter(model_path=str(path), num_threads=threads)
    interp.allocate_tensors()
    return interp


def tflite_latency_ms(path: Path, repeats: int = 10, threads: int = 1) -> float:
    """Measures the median inference time of a TFLite model.

    Args:
        path: ``.tflite`` file.
        repeats: Timed runs after one warm-up run.
        threads: Number of CPU threads.

    Returns:
        Median latency per inference in milliseconds.
    """
    interp = _interpreter(path, threads)
    inp = interp.get_input_details()[0]
    x = np.random.default_rng(0).normal(size=inp["shape"]).astype(np.float32)
    times = []
    for i in range(repeats + 1):
        t0 = time.perf_counter()
        interp.set_tensor(inp["index"], x)
        interp.invoke()
        if i:
            times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))


def tflite_predict(path: Path, x: np.ndarray) -> float:
    """Runs a TFLite model on one input.

    Args:
        path: ``.tflite`` file.
        x: Input of shape (1, feature, time, 1).

    Returns:
        The model output.
    """
    interp = _interpreter(path, 1)
    interp.set_tensor(interp.get_input_details()[0]["index"], x.astype(np.float32))
    interp.invoke()
    return float(interp.get_tensor(interp.get_output_details()[0]["index"]).ravel()[0])


def feature_latency_ms(feature: str, seq_len: int, sr: int, params: dict | None = None,
                       repeats: int = 3) -> float:
    """Measures the median time to compute a feature for one window.

    Args:
        feature: Feature name.
        seq_len: Samples per window.
        sr: Sample rate in Hz.
        params: Extra arguments for the extractor.
        repeats: Timed runs after one warm-up run.

    Returns:
        Median time in milliseconds.
    """
    audio = np.random.default_rng(0).normal(0, 0.05, seq_len).astype(np.float32)
    times = []
    for i in range(repeats + 1):
        t0 = time.perf_counter()
        features.extract(feature, audio, sr, params)
        if i:
            times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))


def profile_run(run_dir) -> dict:
    """Exports a trained run to TFLite and measures its efficiency.

    Writes ``model.tflite`` and ``efficiency.json`` to the run folder. Export
    failures are recorded in the ``error`` field instead of raised, so a
    benchmark keeps going.

    Args:
        run_dir: Run folder from ``train``.

    Returns:
        Dict with ``params``, ``tflite_kb``, ``tflite_ms`` (model only),
        ``feature_ms`` (feature extraction) and ``error``.
    """
    from .estimator import RainfallEstimator

    run_dir = resolve(run_dir)
    est = RainfallEstimator.from_run(run_dir)
    result = {"params": int(est.model.count_params()), "tflite_kb": None, "tflite_ms": None,
              "feature_ms": feature_latency_ms(est.feature, est.seq_len, est.sampling_rate,
                                               est.feature_params),
              "error": None}
    try:
        path = export_tflite(est.model, run_dir / TFLITE_FILE)
        result["tflite_kb"] = round(path.stat().st_size / 1024, 1)
        result["tflite_ms"] = tflite_latency_ms(path)
    except Exception as exc:
        logger.exception("TFLite export of %s failed", run_dir.name)
        result["error"] = f"{type(exc).__name__}: {exc}"
    (run_dir / EFFICIENCY_FILE).write_text(json.dumps(result, indent=2))
    logger.info("%s: %d params, tflite %s KB, model %s ms, feature %.0f ms (this machine, 1 thread)",
                run_dir.name, result["params"], result["tflite_kb"],
                None if result["tflite_ms"] is None else round(result["tflite_ms"], 1),
                result["feature_ms"])
    return result
