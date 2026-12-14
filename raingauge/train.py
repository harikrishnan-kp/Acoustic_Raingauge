"""Train a model on a prepared dataset. Each run gets its own folder under runs/."""
from __future__ import annotations

import json
import logging
import math
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from . import dataset, features
from .config import ensure_dir, resolve, timestamp_name
from .estimator import RUN_META, WEIGHTS_FILE
from .models import build_model

logger = logging.getLogger(__name__)


def make_sequence(paths, targets, feature: str, sr: int, params: dict, seq_len: int,
                  batch_size: int, shuffle: bool = False, seed: int = 0):
    """Creates a Keras data loader over saved audio windows.

    Windows are loaded from ``.npy`` files and the feature is computed per
    batch, so features never have to be stored.

    Args:
        paths: ``.npy`` window files.
        targets: Rainfall in mm for each window.
        feature: Feature name.
        sr: Sample rate of the windows in Hz.
        params: Extra arguments for the feature extractor.
        seq_len: Samples per model input; windows are cropped or padded to it.
        batch_size: Windows per batch.
        shuffle: Shuffle the order at the start and after every epoch.
        seed: Random seed for shuffling.

    Returns:
        A ``keras.utils.Sequence`` yielding ``(features, targets)`` batches.
    """
    import keras

    class WindowSequence(keras.utils.Sequence):
        """Batches of (feature, target) computed from saved windows."""

        def __init__(self):
            """Initialises the order of the windows (shuffled if requested)."""
            super().__init__()
            self.paths = list(paths)
            self.targets = np.asarray(targets, dtype=np.float32)
            self.order = np.arange(len(self.paths))
            self.rng = np.random.default_rng(seed)
            if shuffle:
                self.rng.shuffle(self.order)

        def __len__(self):
            """Returns the number of batches, including a final partial one."""
            return math.ceil(len(self.paths) / batch_size)

        def __getitem__(self, i):
            """Loads batch ``i``.

            Args:
                i: Batch index.

            Returns:
                A tuple ``(x, y)`` with x of shape (batch, feature, time, 1)
                and y of shape (batch, 1).
            """
            idx = self.order[i * batch_size:(i + 1) * batch_size]
            x = np.stack([features.extract(feature, _fit(np.load(self.paths[j]), seq_len), sr, params)
                          for j in idx])
            return x, self.targets[idx].reshape(-1, 1)

        def on_epoch_end(self):
            """Reshuffles the order after each epoch if shuffling is on."""
            if shuffle:
                self.rng.shuffle(self.order)

    return WindowSequence()


def _fit(audio: np.ndarray, seq_len: int) -> np.ndarray:
    """Keeps the last ``seq_len`` samples, or zero-pads at the start.

    Args:
        audio: Audio samples.
        seq_len: Wanted length.

    Returns:
        Array of length ``seq_len``.
    """
    if len(audio) >= seq_len:
        return audio[-seq_len:]
    return np.pad(audio, (seq_len - len(audio), 0))


def train(cfg: dict, dataset_dir, run_dir: Optional[Path] = None, evaluate: bool = True,
          profile: bool = True) -> Path:
    """Trains a model and saves everything needed to reuse it.

    Balances and splits the dataset, trains with the test split as validation
    data and keeps the weights with the lowest validation loss. Writes
    ``run.json``, ``model.weights.h5``, ``history.csv``, ``loss.png``,
    ``train.csv`` and ``test.csv`` to the run folder, then optionally the
    evaluation and the TFLite export with efficiency figures.

    Args:
        cfg: Loaded config; uses the ``train`` and ``features`` sections.
        dataset_dir: Dataset built by ``prepare``.
        run_dir: Output folder. Defaults to
            ``runs/<time>_<feature>_<model>``.
        evaluate: Evaluate the best weights on the test split afterwards.
        profile: Export ``model.tflite`` and measure size and latency
            afterwards (see :func:`raingauge.edge.profile_run`).

    Returns:
        The absolute run folder.

    Raises:
        ValueError: If the dataset is too small to split, or the feature or
            model is unknown or incompatible.
    """
    import keras

    t = cfg["train"]
    feature, model_name = t["feature"], t["model"]
    params = cfg["features"].get(feature) or {}
    index, meta = dataset.load_dataset(dataset_dir)
    sr, seq_len = int(meta["sampling_rate"]), int(meta["seq_len"])

    if run_dir is None:
        run_dir = resolve(cfg["paths"]["runs_dir"]) / f"{timestamp_name(datetime.now())[:19]}_{feature}_{model_name}"
    run_dir = ensure_dir(run_dir)

    data = dataset.balance_zeros(index, t.get("zero_ratio"), t["seed"])
    train_df, test_df = dataset.split(data, t["test_size"], t["seed"])
    train_df.to_csv(run_dir / "train.csv", index=False)
    test_df.to_csv(run_dir / "test.csv", index=False)
    logger.info("Train %d windows, test %d windows", len(train_df), len(test_df))

    keras.utils.set_random_seed(t["seed"])
    input_shape = features.feature_shape(feature, seq_len, sr, params)
    model = build_model(model_name, input_shape)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=t["learning_rate"]),
                  loss="mean_squared_error", metrics=["mae"])
    logger.info("Model %s, feature %s, input %s, %d parameters",
                model_name, feature, input_shape, model.count_params())

    run_meta = {
        "feature": feature, "feature_params": params, "model": model_name,
        "seq_len": seq_len, "sampling_rate": sr, "input_shape": list(input_shape),
        "dataset": str(resolve(dataset_dir)), "train": t,
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    (run_dir / RUN_META).write_text(json.dumps(run_meta, indent=2))

    seq = lambda df, shuffle: make_sequence(df["path"], df["target"], feature, sr, params, seq_len,  # noqa: E731
                                            t["batch_size"], shuffle, t["seed"])
    history = model.fit(
        seq(train_df, True),
        validation_data=seq(test_df, False),
        epochs=t["epochs"],
        callbacks=[
            keras.callbacks.ModelCheckpoint(str(run_dir / WEIGHTS_FILE), monitor="val_loss",
                                            save_best_only=True, save_weights_only=True),
            keras.callbacks.CSVLogger(str(run_dir / "history.csv")),
        ],
    )
    hist = pd.DataFrame(history.history)
    run_meta["best_epoch"] = int(hist["val_loss"].idxmin()) + 1
    run_meta["best_val_loss"] = float(hist["val_loss"].min())
    (run_dir / RUN_META).write_text(json.dumps(run_meta, indent=2))
    _plot_history(hist, run_dir / "loss.png")
    logger.info("Best val_loss %.4f at epoch %d; weights saved to %s",
                run_meta["best_val_loss"], run_meta["best_epoch"], run_dir / WEIGHTS_FILE)

    if evaluate:
        from .evaluate import evaluate_run
        evaluate_run(run_dir)
    if profile:
        from .edge import profile_run
        profile_run(run_dir)
    return run_dir


def _plot_history(hist: pd.DataFrame, path: Path) -> None:
    """Plots the training and validation loss per epoch.

    Args:
        hist: Keras history as a DataFrame with ``loss`` and ``val_loss``.
        path: PNG file to write.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(range(1, len(hist) + 1), hist["loss"], label="train")
    ax.plot(range(1, len(hist) + 1), hist["val_loss"], label="validation")
    ax.set_xlabel("epoch")
    ax.set_ylabel("MSE loss")
    ax.set_yscale("log")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
