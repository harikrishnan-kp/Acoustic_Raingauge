"""Continuous audio recording from the ALSA default device (Raspberry Pi)."""
from __future__ import annotations

import logging
import queue
import subprocess
import threading
import wave
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import numpy as np

from .config import timestamp_name

logger = logging.getLogger(__name__)

# arecord sample formats we can decode -> little-endian numpy dtype
_SAMPLE_FORMATS = {
    "S16": np.dtype("<i2"),
    "S16_LE": np.dtype("<i2"),
    "S32": np.dtype("<i4"),
    "S32_LE": np.dtype("<i4"),
}


def sample_dtype(resolution: str) -> np.dtype:
    """Maps an ``arecord`` sample format to a numpy dtype.

    Args:
        resolution: ``S16``, ``S16_LE``, ``S32`` or ``S32_LE`` (case-insensitive).

    Returns:
        The matching little-endian integer dtype.

    Raises:
        ValueError: If the format is not supported.
    """
    try:
        return _SAMPLE_FORMATS[resolution.upper()]
    except KeyError:
        raise ValueError(
            f"Unsupported resolution '{resolution}', use one of {sorted(_SAMPLE_FORMATS)}"
        ) from None


def pcm_to_float(raw: bytes, dtype: np.dtype, channels: int = 1) -> np.ndarray:
    """Converts raw integer PCM to mono float32 in [-1, 1).

    The scaling matches ``librosa.load`` (soundfile), which is how the
    training data is read, so live and recorded audio look the same to the
    model.

    Args:
        raw: Interleaved PCM bytes.
        dtype: Sample dtype, see :func:`sample_dtype`.
        channels: Number of interleaved channels; they are averaged to mono.

    Returns:
        Mono float32 samples.
    """
    samples = np.frombuffer(raw, dtype=dtype)
    audio = samples.astype(np.float32) / float(2 ** (8 * dtype.itemsize - 1))
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return audio


class AudioBuffer:
    """Accumulates audio and hands out consecutive, non-overlapping windows.

    Attributes:
        window_samples: Length of one window in samples.
        buffer: Samples not yet returned in a window.
    """

    def __init__(self, sampling_rate: int, window_sec: float):
        """Initialises an empty buffer.

        Args:
            sampling_rate: Sample rate in Hz.
            window_sec: Window length in seconds.
        """
        self.window_samples = int(sampling_rate * window_sec)
        self.buffer = np.array([], dtype=np.float32)

    def add(self, chunk: Optional[np.ndarray]) -> None:
        """Appends samples to the buffer.

        Args:
            chunk: Samples to add; None or empty input is ignored.
        """
        if chunk is None or len(chunk) == 0:
            return
        self.buffer = np.concatenate([self.buffer, np.asarray(chunk, dtype=np.float32).ravel()])

    def get_windows(self) -> List[np.ndarray]:
        """Removes and returns every complete window in the buffer.

        Returns:
            Complete windows, oldest first; possibly empty. Leftover samples
            stay in the buffer.
        """
        windows = []
        while len(self.buffer) >= self.window_samples:
            windows.append(self.buffer[: self.window_samples])
            self.buffer = self.buffer[self.window_samples :]
        return windows


class AudioRecorder:
    """Records audio continuously with ``arecord`` and saves and/or windows it.

    A single ``arecord`` stream is used, so there are no gaps between clips.
    The stream is split into ``clip_sec`` clips. If ``save_dir`` is given,
    every clip is written there as ``yyyy_mm_dd_hh_mm_ss_micro.wav`` (clip
    start time). If ``window_sec`` is given, clips are also grouped into
    windows for live inference.

    Example::

        rec = AudioRecorder(8000, "S32", clip_sec=10, window_sec=180, save_dir=Path("wav"))
        rec.start()
        window = rec.get_window(timeout=360)
        rec.stop()

    Attributes:
        RESTART_DELAY_SEC: Wait before restarting a failed ``arecord``.
        MAX_PENDING_WINDOWS: Windows kept when inference falls behind; older
            ones are dropped.
        clips_recorded: Number of clips handled so far.
    """

    RESTART_DELAY_SEC = 5
    MAX_PENDING_WINDOWS = 2

    def __init__(self, sampling_rate: int, resolution: str = "S32", channels: int = 1,
                 clip_sec: float = 10, window_sec: Optional[float] = None,
                 save_dir: Optional[Path] = None):
        """Initialises the recorder without starting it.

        Args:
            sampling_rate: Sample rate in Hz.
            resolution: ``arecord`` sample format, see :func:`sample_dtype`.
            channels: Number of channels to record.
            clip_sec: Length of each clip in seconds.
            window_sec: If set, also build windows of this length for
                :meth:`get_window`.
            save_dir: If set, save every clip as a wav file here (created if
                missing).

        Raises:
            ValueError: If ``resolution`` is not supported.
        """
        self.sampling_rate = int(sampling_rate)
        self.resolution = str(resolution)
        self.channels = int(channels)
        self.clip_sec = float(clip_sec)
        self.dtype = sample_dtype(self.resolution)
        self.save_dir = Path(save_dir) if save_dir else None
        if self.save_dir:
            self.save_dir.mkdir(parents=True, exist_ok=True)

        self._buffer = AudioBuffer(self.sampling_rate, window_sec) if window_sec else None
        self._windows: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=self.MAX_PENDING_WINDOWS)
        self._stop = threading.Event()
        self._process: Optional[subprocess.Popen] = None
        self._stderr_tail: deque = deque(maxlen=20)
        self.clips_recorded = 0

    @classmethod
    def from_config(cls, cfg: dict, **kwargs) -> "AudioRecorder":
        """Creates a recorder from the ``audio`` section of the config.

        Args:
            cfg: Loaded config.
            **kwargs: Extra constructor arguments (``window_sec``, ``save_dir``).

        Returns:
            A new, not yet started recorder.
        """
        a = cfg["audio"]
        return cls(a["sampling_rate"], a["resolution"], a.get("channels", 1), a["clip_sec"], **kwargs)

    # ------------------------------------------------------------------ public
    def start(self) -> None:
        """Starts recording in a background daemon thread."""
        self._stop.clear()
        threading.Thread(target=self.run, name="audio-recorder", daemon=True).start()

    def stop(self) -> None:
        """Stops recording and terminates ``arecord``."""
        self._stop.set()
        self._terminate()

    def get_window(self, timeout: Optional[float] = None) -> Optional[np.ndarray]:
        """Waits for the next full window.

        Args:
            timeout: Seconds to wait; None waits forever.

        Returns:
            The next window as float32 mono samples, or None on timeout.
        """
        try:
            return self._windows.get(timeout=timeout)
        except queue.Empty:
            return None

    def run(self) -> None:
        """Records until :meth:`stop` is called, restarting ``arecord`` if it fails.

        Blocks; :meth:`start` runs it in a thread.
        """
        while not self._stop.is_set():
            try:
                self._stream()
            except Exception:
                if not self._stop.is_set():
                    logger.exception("Audio recording failed, restarting in %ss", self.RESTART_DELAY_SEC)
            self._stop.wait(self.RESTART_DELAY_SEC)

    # ---------------------------------------------------------------- internal
    def _arecord_cmd(self) -> List[str]:
        """Builds the ``arecord`` command line.

        Returns:
            Command that streams raw PCM to stdout.
        """
        return ["arecord", "-q", "-t", "raw", "-f", self.resolution,
                "-r", str(self.sampling_rate), "-c", str(self.channels), "-"]

    def _clip_bytes(self) -> int:
        """Returns the number of PCM bytes in one clip."""
        return int(self.clip_sec * self.sampling_rate) * self.channels * self.dtype.itemsize

    def _stream(self) -> None:
        """Runs one ``arecord`` process and handles clips until it stops.

        Raises:
            RuntimeError: If ``arecord`` exits while recording is still wanted.
        """
        chunk_bytes = self._clip_bytes()
        self._stderr_tail.clear()
        self._process = subprocess.Popen(self._arecord_cmd(), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        threading.Thread(target=self._drain_stderr, args=(self._process,), daemon=True).start()
        try:
            while not self._stop.is_set():
                clip_start = datetime.now()
                raw = self._read_exact(self._process.stdout, chunk_bytes)
                if len(raw) < chunk_bytes:
                    if self._stop.is_set():
                        return
                    raise RuntimeError("arecord stopped unexpectedly: " + " | ".join(self._stderr_tail))
                self.handle_clip(raw, clip_start)
        finally:
            self._terminate()

    def _drain_stderr(self, process: subprocess.Popen) -> None:
        """Keeps the last stderr lines of ``arecord`` for error messages.

        Args:
            process: The running ``arecord`` process.
        """
        for line in process.stderr:
            self._stderr_tail.append(line.decode(errors="replace").strip())

    @staticmethod
    def _read_exact(stream, size: int) -> bytes:
        """Reads ``size`` bytes, or fewer if the stream ends first.

        Args:
            stream: Binary stream to read from.
            size: Number of bytes wanted.

        Returns:
            The bytes read.
        """
        data = bytearray()
        while len(data) < size:
            chunk = stream.read(size - len(data))
            if not chunk:
                break
            data.extend(chunk)
        return bytes(data)

    def handle_clip(self, raw: bytes, clip_start: datetime) -> None:
        """Saves and/or buffers one recorded clip.

        If inference falls behind, the oldest pending window is dropped.

        Args:
            raw: PCM bytes of the clip.
            clip_start: When recording of the clip started; used as file name.
        """
        self.clips_recorded += 1
        if self.save_dir:
            self._save_wav(raw, self.save_dir / (timestamp_name(clip_start) + ".wav"))
        if self._buffer is None:
            return
        self._buffer.add(pcm_to_float(raw, self.dtype, self.channels))
        for window in self._buffer.get_windows():
            if self._windows.full():
                logger.warning("Inference is falling behind, dropping oldest audio window")
                try:
                    self._windows.get_nowait()
                except queue.Empty:
                    pass
            self._windows.put(window)

    def _save_wav(self, raw: bytes, file_path: Path) -> None:
        """Writes PCM bytes as a wav file; errors are logged, not raised.

        Args:
            raw: PCM bytes.
            file_path: Destination wav file.
        """
        try:
            with wave.open(str(file_path), "wb") as wav_file:
                wav_file.setnchannels(self.channels)
                wav_file.setsampwidth(self.dtype.itemsize)
                wav_file.setframerate(self.sampling_rate)
                wav_file.writeframes(raw)
        except OSError as exc:
            logger.error("Could not save %s: %s", file_path, exc)

    def _terminate(self) -> None:
        """Terminates the ``arecord`` process if it is running (kills it after 5 s)."""
        process, self._process = self._process, None
        if process is None or process.poll() is not None:
            return
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
