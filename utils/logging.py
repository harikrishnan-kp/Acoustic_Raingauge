from __future__ import annotations

import csv
import logging
import os
import sys
from datetime import datetime, timedelta

from utils.dir import get_logs_dir

CSV_TIME_FORMAT = "%Y-%m-%d %H:%M:%S.%f"


class ColorFormatter(logging.Formatter):
    """Custom formatter with colored output."""

    COLORS = {
        logging.DEBUG: "\033[36m",  # Cyan
        logging.INFO: "\033[32m",  # Green
        logging.WARNING: "\033[33m",  # Yellow
        logging.ERROR: "\033[31m",  # Red
        logging.CRITICAL: "\033[41m",  # Red background
    }

    BLUE = "\033[34m"
    MAGENTA = "\033[35m"
    RESET = "\033[0m"

    def __init__(self, repo_name: str):
        super().__init__()
        self.repo_name = repo_name

    def format(self, record: logging.LogRecord) -> str:
        level_color = self.COLORS.get(record.levelno, "")
        asctime = self.formatTime(record, "%Y-%m-%d %H:%M:%S")
        message = (
            f"{asctime} "
            f"{self.MAGENTA}[{self.repo_name}]{self.RESET} "
            f"{level_color}[{record.levelname}]{self.RESET} "
            f"{self.BLUE}[{record.name}]{self.RESET} "
            f"{record.getMessage()}"
        )
        if record.exc_info:
            message += "\n" + self.formatException(record.exc_info)
        return message


def _resolve_log_level() -> int:
    """Return the numeric log level from the ``LOG_LEVEL`` env-var.

    Accepts both numeric strings (``"10"``) and level names (``"DEBUG"``).
    Falls back to ``logging.INFO`` when the variable is unset or invalid.
    """
    env = os.environ.get("LOG_LEVEL", "").strip().upper()
    if not env:
        return logging.INFO
    try:
        return int(env)
    except ValueError:
        return getattr(logging, env, logging.INFO)


def configure_logging(
    *,
    level: int | None = None,
    repo_name: str = "Acoustic Raingauge",
    log_file: str | None = None,
) -> None:
    """Configure application logging.

    When *level* is ``None`` the ``LOG_LEVEL`` environment variable is
    consulted; if that is also unset the default ``logging.INFO`` is used.
    If *log_file* is given, logs are also appended to that file in the
    logs directory.
    """
    if level is None:
        level = _resolve_log_level()

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(ColorFormatter(repo_name))

    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    # Prevent duplicate handlers when configure_logging() is called multiple times.
    root_logger.handlers.clear()
    root_logger.addHandler(handler)

    if log_file:
        file_handler = logging.FileHandler(os.path.join(get_logs_dir(), log_file))
        file_handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] [%(name)s] %(message)s")
        )
        root_logger.addHandler(file_handler)


def log_time_remaining(logger: logging.Logger, end_time: datetime) -> None:
    time_left = max(end_time - datetime.now(), timedelta(0))
    hours, remainder = divmod(time_left.seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    logger.info(
        "Time left: %d days %d hours %d minutes and %d seconds",
        time_left.days, hours, minutes, seconds,
    )


def format_csv_time(time: datetime) -> str:
    """Timestamp format expected by the data preprocessing scripts."""
    return time.strftime(CSV_TIME_FORMAT)


def append_csv(file_path, header: list, row: list) -> None:
    """Append one row to a CSV file, writing the header if the file is new."""
    file_exists = os.path.isfile(file_path)
    with open(file_path, "a", newline="") as csv_file:
        writer = csv.writer(csv_file)
        if not file_exists:
            writer.writerow(header)
        writer.writerow(row)


def save_csv(time: datetime, rain: float, file_name: str, session_dir) -> None:
    """Append a (time, rainfall) row to ``session_dir/file_name``."""
    append_csv(
        os.path.join(session_dir, file_name),
        ["time", "rainfall"],
        [format_csv_time(time), rain],
    )
