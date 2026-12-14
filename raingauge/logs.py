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
    """Log formatter that colours the level and logger name for terminals.

    Attributes:
        COLORS: ANSI colour code for each log level.
        BLUE: ANSI code used for the logger name.
        RESET: ANSI reset code.
    """

    COLORS = {
        logging.DEBUG: "\033[36m",
        logging.INFO: "\033[32m",
        logging.WARNING: "\033[33m",
        logging.ERROR: "\033[31m",
        logging.CRITICAL: "\033[41m",
    }
    BLUE, RESET = "\033[34m", "\033[0m"

    def format(self, record: logging.LogRecord) -> str:
        """Formats one record as ``time [LEVEL] [logger] message``.

        Args:
            record: The log record.

        Returns:
            The coloured log line, followed by the traceback if there is one.
        """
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
    """Configures the root logger. Safe to call more than once.

    Logs go to stdout (coloured when it is a terminal) and, optionally, to a
    file. Also lowers TensorFlow's C++ log level.

    Args:
        level: Level name such as ``"DEBUG"``. Defaults to ``$LOG_LEVEL``,
            then ``INFO``.
        log_file: If given, logs are also appended to this file.
    """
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
    """Formats a time for the ``time`` column of label and estimate CSVs.

    Args:
        t: Time to format.

    Returns:
        ``yyyy-mm-dd hh:mm:ss.micro``.
    """
    return t.strftime(CSV_TIME_FORMAT)


def append_csv(file_path, header: list, row: list) -> None:
    """Appends one row to a CSV file, writing the header if the file is new.

    Args:
        file_path: CSV file to append to.
        header: Column names, written only when the file does not exist yet.
        row: Values of the row.
    """
    file_path = Path(file_path)
    new = not file_path.is_file()
    with open(file_path, "a", newline="") as f:
        writer = csv.writer(f)
        if new:
            writer.writerow(header)
        writer.writerow(row)
