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

from utils.dir import get_data_dir
from utils.helper import config, time_stamp_fnamer

logger = logging.getLogger(__name__)

# arecord sample formats we can decode -> little-endian numpy dtype
_SAMPLE_FORMATS = {
    "S16": np.dtype("<i2"),
    "S16_LE": np.dtype("<i2"),
    "S32": np.dtype("<i4"),
    "S32_LE": np.dtype("<i4"),
}


def sample_dtype(resolution: str) -> np.dtype:
    try:
        return _SAMPLE_FORMATS[resolution.upper()]
    except KeyError:
        raise ValueError(
            f"Unsupported resolution '{resolution}', use one of {sorted(_SAMPLE_FORMATS)}"
        ) from None


def pcm_to_float(raw: bytes, dtype: np.dtype, channels: int = 1) -> np.ndarray:
    """
    Convert raw integer PCM to float32 in [-1, 1), mono.

    Scaling matches ``librosa.load`` (soundfile), which is what the model was
    trained on.
    """
    samples = np.frombuffer(raw, dtype=dtype)
    audio = samples.astype(np.float32) / float(2 ** (8 * dtype.itemsize - 1))
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return audio


class AudioBuffer:
    """
    Accumulates audio chunks and hands out consecutive, non-overlapping
    windows of a fixed length.

    Example:
        >>> buffer = AudioBuffer(sampling_rate=8000, process_window_sec=1.0)
        >>> buffer.add(np.zeros(12000))
        >>> windows = buffer.get_windows()   # one window of 8000 samples
    """

    def __init__(self, sampling_rate: int, process_window_sec: float):
        self.sampling_rate = sampling_rate
        self.window_samples = int(sampling_rate * process_window_sec)
        self.buffer = np.array([], dtype=np.float32)

    def add(self, chunk: Optional[np.ndarray]) -> None:
        if chunk is None or len(chunk) == 0:
            return
        chunk = np.asarray(chunk, dtype=np.float32).ravel()
        self.buffer = np.concatenate([self.buffer, chunk])

    def get_windows(self) -> List[np.ndarray]:
        windows = []
        while len(self.buffer) >= self.window_samples:
            windows.append(self.buffer[: self.window_samples])
            self.buffer = self.buffer[self.window_samples :]
        return windows

    def is_ready(self) -> bool:
        return len(self.buffer) >= self.window_samples

    def clear(self) -> None:
        self.buffer = np.array([], dtype=np.float32)


class AudioManager:
    """
    Records audio continuously from the default ALSA device with a single
    ``arecord`` stream (no gaps between clips), splits it into clips of
    ``sample_duration_sec`` and groups those into inference windows of
    ``infer_interval_sec``.

    In training mode every clip is also saved as a timestamped wav file in
    ``data/`` so it can be paired with the mechanical rain gauge labels.

    Usage:
        manager = AudioManager()
        manager.start()
        window = manager.get_window()   # blocks until a full window is ready
        manager.stop()
    """

    RESTART_DELAY_SEC = 5
    MAX_PENDING_WINDOWS = 2

    def __init__(self, save_audio: Optional[bool] = None, window_sec: Optional[float] = None,
                 data_dir: Optional[Path] = None):
        self.sampling_rate = int(config["sampling_rate"])
        self.resolution = str(config["resolution"])
        self.channels = int(config.get("channels", 1))
        self.clip_sec = float(config["sample_duration_sec"])
        self.dtype = sample_dtype(self.resolution)
        self.save_audio = (not config["field_deployed"]) if save_audio is None else save_audio
        self.data_dir = Path(data_dir) if data_dir else get_data_dir()

        self._buffer = AudioBuffer(self.sampling_rate, window_sec or float(config["infer_interval_sec"]))
        self._windows: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=self.MAX_PENDING_WINDOWS)
        self._stop = threading.Event()
        self._process: Optional[subprocess.Popen] = None
        self._stderr_tail: deque = deque(maxlen=20)
        self._thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------------ public
    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self.run, name="audio-recorder", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._terminate()

    def get_window(self, timeout: Optional[float] = None) -> Optional[np.ndarray]:
        """Next full inference window (float32 mono), or None on timeout."""
        try:
            return self._windows.get(timeout=timeout)
        except queue.Empty:
            return None

    def is_ready(self) -> bool:
        return not self._windows.empty()

    def run(self) -> None:
        """Record until stop() is called, restarting arecord if it fails."""
        while not self._stop.is_set():
            try:
                self._stream()
            except Exception:
                if not self._stop.is_set():
                    logger.exception("Audio recording failed, restarting in %ss", self.RESTART_DELAY_SEC)
            self._stop.wait(self.RESTART_DELAY_SEC)

    # ---------------------------------------------------------------- internal
    def _arecord_cmd(self) -> List[str]:
        return [
            "arecord", "-q",
            "-t", "raw",
            "-f", self.resolution,
            "-r", str(self.sampling_rate),
            "-c", str(self.channels),
            "-",
        ]

    def _clip_bytes(self) -> int:
        return int(self.clip_sec * self.sampling_rate) * self.channels * self.dtype.itemsize

    def _stream(self) -> None:
        chunk_bytes = self._clip_bytes()
        self._stderr_tail.clear()
        self._process = subprocess.Popen(
            self._arecord_cmd(), stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        threading.Thread(target=self._drain_stderr, args=(self._process,), daemon=True).start()
        try:
            while not self._stop.is_set():
                clip_start = datetime.now()
                raw = self._read_exact(self._process.stdout, chunk_bytes)
                if len(raw) < chunk_bytes:
                    if self._stop.is_set():
                        return
                    raise RuntimeError(
                        "arecord stopped unexpectedly: " + " | ".join(self._stderr_tail)
                    )
                self.handle_clip(raw, clip_start)
        finally:
            self._terminate()

    def _drain_stderr(self, process: subprocess.Popen) -> None:
        for line in process.stderr:
            self._stderr_tail.append(line.decode(errors="replace").strip())

    @staticmethod
    def _read_exact(stream, size: int) -> bytes:
        data = bytearray()
        while len(data) < size:
            chunk = stream.read(size - len(data))
            if not chunk:
                break
            data.extend(chunk)
        return bytes(data)

    def handle_clip(self, raw: bytes, clip_start: datetime) -> None:
        """Save (training mode) and buffer one recorded clip."""
        if self.save_audio:
            self._save_wav(raw, self.data_dir / (time_stamp_fnamer(clip_start) + ".wav"))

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
        try:
            with wave.open(str(file_path), "wb") as wav_file:
                wav_file.setnchannels(self.channels)
                wav_file.setsampwidth(self.dtype.itemsize)
                wav_file.setframerate(self.sampling_rate)
                wav_file.writeframes(raw)
        except OSError as exc:
            logger.error("Could not save %s: %s", file_path, exc)

    def _terminate(self) -> None:
        process, self._process = self._process, None
        if process is None or process.poll() is not None:
            return
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
