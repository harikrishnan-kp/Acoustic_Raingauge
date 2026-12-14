"""Logging setup and small CSV helpers."""
from __future__ import annotations

import csv
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

from .config import CSV_TIME_FORMAT


class ColorFormatter(logging.Formatter):
    COLORS = {
        logging.DEBUG: "\033[36m",
        logging.INFO: "\033[32m",
        logging.WARNING: "\033[33m",
        logging.ERROR: "\033[31m",
        logging.CRITICAL: "\033[41m",
    }
    BLUE, RESET = "\033[34m", "\033[0m"

    def format(self, record: logging.LogRecord) -> str:
        color = self.COLORS.get(record.levelno, "")
        msg = (
            f"{self.formatTime(record, '%Y-%m-%d %H:%M:%S')} "
            f"{color}[{record.levelname}]{self.RESET} "
            f"{self.BLUE}[{record.name}]{self.RESET} {record.getMessage()}"
        )
        if record.exc_info:
            msg += "\n" + self.formatException(record.exc_info)
        return msg


def configure_logging(level: Optional[str] = None, log_file: Optional[Path] = None) -> None:
    """Log to stdout (and optionally a file). Level defaults to $LOG_LEVEL or INFO."""
    level = (level or os.environ.get("LOG_LEVEL") or "INFO").upper()
    root = logging.getLogger()
    root.setLevel(getattr(logging, level, logging.INFO))
    root.handlers.clear()

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(ColorFormatter() if sys.stdout.isatty() else
                         logging.Formatter("%(asctime)s [%(levelname)s] [%(name)s] %(message)s"))
    root.addHandler(handler)
    if log_file:
        fh = logging.FileHandler(log_file)
        fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] [%(name)s] %(message)s"))
        root.addHandler(fh)

    # TensorFlow is very chatty on import.
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


def format_csv_time(t: datetime) -> str:
    return t.strftime(CSV_TIME_FORMAT)


def append_csv(file_path, header: list, row: list) -> None:
    """Append one row, writing the header if the file is new."""
    file_path = Path(file_path)
    new = not file_path.is_file()
    with open(file_path, "a", newline="") as f:
        writer = csv.writer(f)
        if new:
            writer.writerow(header)
        writer.writerow(row)
