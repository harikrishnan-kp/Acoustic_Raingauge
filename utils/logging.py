from __future__ import annotations

import logging
import os
import sys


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
) -> None:
    """Configure application logging.

    When *level* is ``None`` the ``LOG_LEVEL`` environment variable is
    consulted; if that is also unset the default ``logging.INFO`` is used.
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
