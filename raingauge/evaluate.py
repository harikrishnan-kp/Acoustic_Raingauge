"""Metrics, evaluation of a trained run and comparison of estimates with Davis labels."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .config import resolve
from .dataset import load_dataset

logger = logging.getLogger(__name__)


def regression_metrics(y_true, y_pred) -> dict:
    """
    MAE, RMSE, R², Pearson/Spearman correlation, MAPE on rainy windows only
    (as in the original notebook) and the error in total rainfall.
    """
    from scipy import stats
    from sklearn.metrics import r2_score

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    wet = y_true != 0
    varies = len(y_true) > 1 and np.std(y_true) > 0 and np.std(y_pred) > 0
    total_true, total_pred = float(y_true.sum()), float(y_pred.sum())
    return {
        "n": int(len(y_true)),
        "n_rain": int(wet.sum()),
        "mae": float(np.mean(np.abs(err))) if len(err) else float("nan"),
        "rmse": float(np.sqrt(np.mean(err ** 2))) if len(err) else float("nan"),
        "r2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else float("nan"),
        "pearson": float(stats.pearsonr(y_true, y_pred)[0]) if varies else float("nan"),
        "spearman": float(stats.spearmanr(y_true, y_pred)[0]) if varies else float("nan"),
        "mape_rain_pct": float(np.mean(np.abs(err[wet] / y_true[wet])) * 100) if wet.any() else float("nan"),
        "total_true_mm": total_true,
        "total_pred_mm": total_pred,
        "total_error_pct": (total_pred - total_true) / total_true * 100 if total_true else float("nan"),
    }


def format_metrics(m: dict) -> str:
    return (f"n={m['n']} (rain {m['n_rain']})  MAE={m['mae']:.3f} mm  RMSE={m['rmse']:.3f} mm  "
            f"R²={m['r2']:.3f}  r={m['pearson']:.3f}  ρ={m['spearman']:.3f}  "
            f"MAPE(rain)={m['mape_rain_pct']:.1f}%  total {m['total_pred_mm']:.1f} / "
            f"{m['total_true_mm']:.1f} mm")


def evaluate_run(run_dir, dataset_dir: Optional[str] = None, out_dir: Optional[Path] = None) -> dict:
    """
    Evaluate a run on its own test split, or on every window of another
    prepared dataset. Writes predictions.csv, metrics.json and scatter.png.
    """
    from .estimator import RainfallEstimator
    from .train import make_sequence

    run_dir = resolve(run_dir)
    if dataset_dir:
        data, _ = load_dataset(dataset_dir)
        out_dir = resolve(out_dir) if out_dir else run_dir / f"eval_{resolve(dataset_dir).name}"
    else:
        data = pd.read_csv(run_dir / "test.csv")
        out_dir = resolve(out_dir) if out_dir else run_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    est = RainfallEstimator.from_run(run_dir)
    seq = make_sequence(data["path"], data["target"], est.feature, est.sampling_rate,
                        est.feature_params, est.seq_len, batch_size=8)
    raw = np.concatenate([est.predict(seq[i][0]) for i in range(len(seq))]) if len(seq) else np.zeros(0)

    preds = pd.DataFrame({"time": data["time"], "target": data["target"],
                          "raw_prediction": raw, "estimate": np.clip(raw, 0, None)})
    preds.to_csv(out_dir / "predictions.csv", index=False)
    metrics = regression_metrics(preds["target"], preds["estimate"])
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    scatter_plot(preds["target"], preds["estimate"], out_dir / "scatter.png", title=run_dir.name)
    logger.info("%s: %s", run_dir.name, format_metrics(metrics))
    return metrics


def compare_with_labels(estimates_csv, labels_csv, tolerance_sec: float = 90,
                        out_dir: Optional[Path] = None) -> dict:
    """
    Match each estimate (``infer`` / ``collect --infer`` output) with the
    nearest Davis label within ``tolerance_sec`` and compute metrics.
    """
    from .dataset import read_labels

    est = pd.read_csv(estimates_csv)
    est["time"] = pd.to_datetime(est["time"])
    est = est.sort_values("time")
    labels = read_labels([labels_csv])
    merged = pd.merge_asof(est, labels, on="time", direction="nearest",
                           tolerance=pd.Timedelta(seconds=tolerance_sec)).dropna(subset=["rainfall"])
    logger.info("Matched %d of %d estimates to labels", len(merged), len(est))
    metrics = regression_metrics(merged["rainfall"], merged["rainfall_estimate"])
    out_dir = resolve(out_dir) if out_dir else Path(estimates_csv).resolve().parent
    out_dir.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_dir / "comparison.csv", index=False)
    (out_dir / "comparison_metrics.json").write_text(json.dumps(metrics, indent=2))
    scatter_plot(merged["rainfall"], merged["rainfall_estimate"], out_dir / "comparison.png",
                 title=Path(estimates_csv).name)
    logger.info("%s", format_metrics(metrics))
    return metrics


def scatter_plot(y_true, y_pred, path: Path, title: str = "") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y_true, y_pred, s=12, alpha=0.7)
    top = max([*np.asarray(y_true, float), *np.asarray(y_pred, float), 0.1])
    ax.plot([0, top], [0, top], "k--", lw=1)
    ax.set_xlabel("Davis gauge rainfall (mm)")
    ax.set_ylabel("Acoustic estimate (mm)")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
