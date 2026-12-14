"""Build a training dataset from recorded wav clips and Davis gauge labels.

For every label (rainfall in the ``window_sec`` ending at ``time``) the clips
overlapping that window are trimmed to it and concatenated; the last
``seq_len`` samples are saved as ``windows/<time>.npy``. Windows without
enough audio are skipped. ``index.csv`` lists ``time, file, target``.
"""
from __future__ import annotations

import bisect
import json
import logging
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import CSV_TIME_FORMAT, parse_timestamp_name, resolve, timestamp_name

logger = logging.getLogger(__name__)

INDEX_FILE = "index.csv"
META_FILE = "dataset.json"
WINDOWS_DIR = "windows"


@dataclass(frozen=True)
class Clip:
    """One recorded wav clip.

    Attributes:
        path: Wav file.
        start: Recording start time, from the file name.
        duration: Length in seconds, from the wav header.
    """

    path: Path
    start: datetime
    duration: float  # seconds

    @property
    def end(self) -> datetime:
        """Time the clip ends (``start + duration``)."""
        return self.start + timedelta(seconds=self.duration)


# ------------------------------------------------------------------ inputs
def list_clips(audio_dirs: Iterable[Path]) -> List[Clip]:
    """Lists all timestamp-named wav files in the given folders.

    Files whose name is not a timestamp are skipped with a warning.

    Args:
        audio_dirs: Folders to search (not recursive).

    Returns:
        Clips sorted by start time.
    """
    import soundfile as sf

    clips = []
    for d in audio_dirs:
        for p in sorted(Path(d).glob("*.wav")):
            try:
                start = parse_timestamp_name(p.name)
            except ValueError:
                logger.warning("Skipping %s: file name is not a timestamp", p.name)
                continue
            clips.append(Clip(p, start, sf.info(str(p)).duration))
    return sorted(clips, key=lambda c: c.start)


def read_labels(label_csvs: Iterable[Path]) -> pd.DataFrame:
    """Reads and merges Davis label CSVs.

    Args:
        label_csvs: CSV files with ``time`` and ``rainfall`` columns
            (``time_stamp`` / ``rainfall_mm`` are accepted as old names).

    Returns:
        DataFrame with ``time`` (datetime) and ``rainfall`` (float), sorted by
        time with duplicate times removed.

    Raises:
        ValueError: If no files are given or a file lacks the columns.
    """
    frames = []
    for path in label_csvs:
        df = pd.read_csv(path)
        df = df.rename(columns={"time_stamp": "time", "rainfall_mm": "rainfall"})
        missing = {"time", "rainfall"} - set(df.columns)
        if missing:
            raise ValueError(f"{path} is missing column(s) {sorted(missing)}")
        frames.append(df[["time", "rainfall"]])
    if not frames:
        raise ValueError("No label files given")
    labels = pd.concat(frames, ignore_index=True)
    labels["time"] = pd.to_datetime(labels["time"])
    labels["rainfall"] = labels["rainfall"].astype(float)
    return labels.sort_values("time").drop_duplicates("time").reset_index(drop=True)


def filter_false_tips(labels: pd.DataFrame, cfg: Optional[dict]) -> pd.DataFrame:
    """Drops the spurious tip the Davis gauge logs around 06:00.

    Args:
        labels: Labels from :func:`read_labels`.
        cfg: ``dataset.false_tip_filter`` section with ``enabled``, ``start``,
            ``end`` (``HH:MM``) and ``value_mm``. None or disabled keeps all.

    Returns:
        Labels without rows of exactly ``value_mm`` between ``start`` and ``end``.
    """
    if not cfg or not cfg.get("enabled"):
        return labels
    start = time.fromisoformat(cfg["start"])
    end = time.fromisoformat(cfg["end"])
    t = labels["time"].dt.time
    bad = (t >= start) & (t <= end) & np.isclose(labels["rainfall"], float(cfg["value_mm"]))
    if bad.any():
        logger.info("Dropping %d false-tip label(s) between %s and %s", int(bad.sum()), start, end)
    return labels[~bad].reset_index(drop=True)


# ----------------------------------------------------------------- stitching
class WindowStitcher:
    """Cuts the audio of ``[end - window_sec, end)`` out of a set of clips.

    Attributes:
        clips: Clips sorted by start time.
        starts: Start times of ``clips``, for binary search.
        sr: Sample rate the audio is loaded at.
        window: Window length.
        max_clip: Longest clip duration, bounds the search for overlapping clips.
    """

    def __init__(self, clips: List[Clip], sampling_rate: int, window_sec: float):
        """Initialises the stitcher.

        Args:
            clips: Clips sorted by start time, from :func:`list_clips`.
            sampling_rate: Rate in Hz to resample the audio to.
            window_sec: Window length in seconds.
        """
        self.clips = clips
        self.starts = [c.start for c in clips]
        self.sr = sampling_rate
        self.window = timedelta(seconds=window_sec)
        self.max_clip = timedelta(seconds=max((c.duration for c in clips), default=0))
        self._load = lru_cache(maxsize=64)(self._load_uncached)

    def _load_uncached(self, path: Path) -> np.ndarray:
        """Loads a clip resampled to ``sr`` (wrapped in an LRU cache as ``_load``).

        Args:
            path: Wav file.

        Returns:
            Mono float32 samples.
        """
        import librosa
        return librosa.load(str(path), sr=self.sr)[0]

    def window_audio(self, end: datetime) -> np.ndarray:
        """Returns the audio recorded in ``[end - window, end)``.

        Clips that only partly overlap the window contribute just the
        overlapping part. Gaps between clips are not filled, so the result
        can be shorter than the window.

        Args:
            end: End of the window (the label time).

        Returns:
            Concatenated float32 samples, possibly empty.
        """
        start = end - self.window
        lo = bisect.bisect_left(self.starts, start - self.max_clip)
        hi = bisect.bisect_left(self.starts, end)
        parts = []
        for clip in self.clips[lo:hi]:
            o_start, o_end = max(clip.start, start), min(clip.end, end)
            if o_end <= o_start:
                continue
            audio = self._load(clip.path)
            i0 = int(round((o_start - clip.start).total_seconds() * self.sr))
            i1 = int(round((o_end - clip.start).total_seconds() * self.sr))
            parts.append(audio[i0:i1])
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)


def prepare(audio_dirs: List[Path], label_csvs: List[Path], out_dir: Path, cfg: dict) -> Path:
    """Builds a dataset: ``windows/*.npy``, ``index.csv`` and ``dataset.json``.

    Args:
        audio_dirs: Folders of timestamp-named wav clips.
        label_csvs: Davis label CSVs.
        out_dir: Output folder (absolute or repo-relative); created if missing.
        cfg: Loaded config (uses ``audio``, ``window_sec`` and ``dataset``).

    Returns:
        The absolute output folder.

    Raises:
        ValueError: If ``seq_len`` is longer than a window, or no clips or
            labels are found.
    """
    sr = int(cfg["audio"]["sampling_rate"])
    window_sec = float(cfg["window_sec"])
    seq_len = int(cfg["dataset"]["seq_len"])
    if seq_len > window_sec * sr:
        raise ValueError(f"dataset.seq_len ({seq_len}) is longer than window_sec * sampling_rate")

    clips = list_clips(audio_dirs)
    if not clips:
        raise ValueError(f"No wav clips found in {[str(d) for d in audio_dirs]}")
    labels = read_labels(label_csvs)
    n_labels = len(labels)
    labels = labels[(labels["time"] > clips[0].start) & (labels["time"] <= clips[-1].end)]
    labels = filter_false_tips(labels, cfg["dataset"].get("false_tip_filter"))
    logger.info("%d clips (%s .. %s), %d labels, %d inside the recording period",
                len(clips), clips[0].start, clips[-1].end, n_labels, len(labels))

    out_dir = resolve(out_dir)
    windows_dir = out_dir / WINDOWS_DIR
    windows_dir.mkdir(parents=True, exist_ok=True)

    stitcher = WindowStitcher(clips, sr, window_sec)
    rows, short = [], 0
    for t, rain in zip(labels["time"], labels["rainfall"]):
        audio = stitcher.window_audio(t.to_pydatetime())
        if len(audio) < seq_len:
            short += 1
            logger.debug("%s: only %d samples, skipping", t, len(audio))
            continue
        name = timestamp_name(t.to_pydatetime()) + ".npy"
        np.save(windows_dir / name, audio[-seq_len:].astype(np.float32))
        rows.append({"time": t.strftime(CSV_TIME_FORMAT), "file": f"{WINDOWS_DIR}/{name}", "target": rain})

    index = pd.DataFrame(rows, columns=["time", "file", "target"])
    index.to_csv(out_dir / INDEX_FILE, index=False)
    meta = {
        "sampling_rate": sr, "seq_len": seq_len, "window_sec": window_sec,
        "audio_dirs": [str(d) for d in audio_dirs], "label_csvs": [str(p) for p in label_csvs],
        "windows": len(index), "skipped_insufficient_audio": short,
        "non_zero": int((index["target"] > 0).sum()), "zero": int((index["target"] == 0).sum()),
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    (out_dir / META_FILE).write_text(json.dumps(meta, indent=2))
    logger.info("Saved %d windows (%d rain, %d dry), skipped %d with too little audio -> %s",
                meta["windows"], meta["non_zero"], meta["zero"], short, out_dir)
    return out_dir


# ------------------------------------------------------------- training use
def load_dataset(dataset_dir) -> Tuple[pd.DataFrame, dict]:
    """Loads a dataset built by :func:`prepare`.

    Args:
        dataset_dir: Dataset folder (absolute or repo-relative).

    Returns:
        A tuple ``(index, meta)``: the index with an added absolute ``path``
        column, and the contents of ``dataset.json``.
    """
    dataset_dir = resolve(dataset_dir)
    meta = json.loads((dataset_dir / META_FILE).read_text())
    index = pd.read_csv(dataset_dir / INDEX_FILE)
    index["path"] = [str(dataset_dir / f) for f in index["file"]]
    return index, meta


def balance_zeros(index: pd.DataFrame, zero_ratio: Optional[float], seed: int = 0) -> pd.DataFrame:
    """Subsamples dry (zero-rain) windows.

    Args:
        index: Dataset index with a ``target`` column.
        zero_ratio: Dry windows to keep, as a fraction of the rainy windows
            (rounded up). None keeps everything.
        seed: Random seed for choosing the dry windows.

    Returns:
        All rainy windows plus the chosen dry ones, sorted by time.
    """
    if zero_ratio is None:
        return index
    wet = index[index["target"] != 0]
    dry = index[index["target"] == 0]
    n_dry = min(len(dry), int(np.ceil(zero_ratio * len(wet))))
    out = pd.concat([wet, dry.sample(n=n_dry, random_state=seed)])
    logger.info("Balanced dataset: %d rain + %d dry windows (of %d dry)", len(wet), n_dry, len(dry))
    return out.sort_values("time").reset_index(drop=True)


def split(index: pd.DataFrame, test_size: float, seed: int = 0) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Randomly splits windows into train and test sets.

    Args:
        index: Dataset index.
        test_size: Fraction (or count) of windows for the test set.
        seed: Random seed; the same seed gives the same split.

    Returns:
        A tuple ``(train, test)``, each sorted by time.

    Raises:
        ValueError: If there are fewer than 2 windows.
    """
    from sklearn.model_selection import train_test_split

    if len(index) < 2:
        raise ValueError(f"Need at least 2 windows to split, dataset has {len(index)}")
    train, test = train_test_split(index, test_size=test_size, random_state=seed)
    return train.sort_values("time").reset_index(drop=True), test.sort_values("time").reset_index(drop=True)
