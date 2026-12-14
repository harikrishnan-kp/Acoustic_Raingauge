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
    """Keras data loader: loads saved windows and computes the feature on the fly."""
    import keras

    class WindowSequence(keras.utils.Sequence):
        def __init__(self):
            super().__init__()
            self.paths = list(paths)
            self.targets = np.asarray(targets, dtype=np.float32)
            self.order = np.arange(len(self.paths))
            self.rng = np.random.default_rng(seed)
            if shuffle:
                self.rng.shuffle(self.order)

        def __len__(self):
            return math.ceil(len(self.paths) / batch_size)

        def __getitem__(self, i):
            idx = self.order[i * batch_size:(i + 1) * batch_size]
            x = np.stack([features.extract(feature, _fit(np.load(self.paths[j]), seq_len), sr, params)
                          for j in idx])
            return x, self.targets[idx].reshape(-1, 1)

        def on_epoch_end(self):
            if shuffle:
                self.rng.shuffle(self.order)

    return WindowSequence()


def _fit(audio: np.ndarray, seq_len: int) -> np.ndarray:
    if len(audio) >= seq_len:
        return audio[-seq_len:]
    return np.pad(audio, (seq_len - len(audio), 0))


def train(cfg: dict, dataset_dir, run_dir: Optional[Path] = None, evaluate: bool = True) -> Path:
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
    return run_dir


def _plot_history(hist: pd.DataFrame, path: Path) -> None:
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
