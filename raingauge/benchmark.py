"""Train and evaluate several feature/model combinations on the same split."""
from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import pandas as pd

from .config import ensure_dir, merged, resolve, timestamp_name
from .edge import EFFICIENCY_FILE

logger = logging.getLogger(__name__)

COLUMNS = ["name", "feature", "model", "mae", "rmse", "r2", "pearson", "spearman",
           "mape_rain_pct", "total_error_pct", "params", "tflite_kb", "tflite_ms", "feature_ms",
           "n", "best_epoch", "run_dir", "error"]


def benchmark(cfg: dict, dataset_dir, only: Optional[List[str]] = None,
              out_dir: Optional[Path] = None) -> pd.DataFrame:
    """Trains and evaluates every experiment in ``benchmark.experiments``.

    Each experiment is a dict with a ``name`` plus ``train.*`` overrides.
    All experiments share the seed, so they use the same split. A failing
    experiment is recorded in the ``error`` column and the rest continue.
    The summary, including model size and latency from
    :func:`raingauge.edge.profile_run`, is rewritten after every experiment.

    Args:
        cfg: Loaded config.
        dataset_dir: Dataset built by ``prepare``.
        only: Names of the experiments to run; None runs all.
        out_dir: Output folder. Defaults to ``runs/benchmark_<time>``; each
            experiment gets a subfolder.

    Returns:
        The summary table, sorted by MAE (failures last).

    Raises:
        ValueError: If ``only`` names an unknown experiment.
    """
    from .train import train

    experiments = cfg["benchmark"]["experiments"]
    if only:
        unknown = set(only) - {e["name"] for e in experiments}
        if unknown:
            raise ValueError(f"Unknown experiment(s) {sorted(unknown)}")
        experiments = [e for e in experiments if e["name"] in only]

    out_dir = ensure_dir(out_dir or resolve(cfg["paths"]["runs_dir"]) /
                         f"benchmark_{timestamp_name(datetime.now())[:19]}")
    rows = []
    for exp in experiments:
        name = exp["name"]
        overrides = {k: v for k, v in exp.items() if k != "name"}
        logger.info("=== %s: %s", name, overrides)
        row = {"name": name, "feature": exp.get("feature"), "model": exp.get("model")}
        try:
            run_dir = train(merged(cfg, "train", **overrides), dataset_dir, out_dir / name)
            row.update(json.loads((run_dir / "metrics.json").read_text()))
            row["best_epoch"] = json.loads((run_dir / "run.json").read_text()).get("best_epoch")
            row["run_dir"] = str(run_dir)
            eff = json.loads((run_dir / EFFICIENCY_FILE).read_text())
            row.update({k: eff[k] for k in ("params", "tflite_kb", "tflite_ms", "feature_ms")})
            if eff.get("error"):
                row["error"] = f"tflite export: {eff['error']}"
        except Exception as exc:  # keep going with the other experiments
            logger.exception("%s failed", name)
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)
        _write_summary(rows, out_dir)

    summary = _write_summary(rows, out_dir)
    logger.info("Benchmark summary (%s):\n%s", out_dir, _markdown(summary))
    return summary


def _write_summary(rows, out_dir: Path) -> pd.DataFrame:
    """Writes ``summary.csv`` and ``summary.md``.

    Args:
        rows: One dict per experiment.
        out_dir: Benchmark folder.

    Returns:
        The summary table, sorted by MAE (failures last).
    """
    df = pd.DataFrame(rows).reindex(columns=COLUMNS)
    df = df.sort_values("mae", na_position="last").reset_index(drop=True)
    df.to_csv(out_dir / "summary.csv", index=False)
    (out_dir / "summary.md").write_text(_markdown(df) + "\n")
    return df


def _markdown(df: pd.DataFrame) -> str:
    """Formats the summary table as Markdown.

    Args:
        df: Summary table.

    Returns:
        A Markdown table; floats are shown with 3 decimals, NaN as empty.
    """
    cols = ["name", "feature", "model", "mae", "rmse", "r2", "pearson", "spearman",
            "mape_rain_pct", "total_error_pct", "params", "tflite_kb", "tflite_ms", "feature_ms",
            "error"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if c == "params" and not pd.isna(v):
                v = int(v)
            cells.append("" if pd.isna(v) else f"{v:.3f}" if isinstance(v, float) else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
