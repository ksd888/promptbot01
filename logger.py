"""Shared logging utilities for the AI crypto trading bot."""

from __future__ import annotations

import logging
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path
from typing import Optional


def setup_logging(
    log_dir: str,
    level: str = "INFO",
    flush_interval_sec: int = 10,
) -> None:
    """
    Configure application-wide logging with both console and rotating file output.

    Args:
        log_dir: Directory where log files are written.
        level: Logging level name, e.g. ``"INFO"`` or ``"DEBUG"``.
        flush_interval_sec: Interval in seconds after which logs are flushed.
    """
    Path(log_dir).mkdir(parents=True, exist_ok=True)

    log_level = getattr(logging, level.upper(), logging.INFO)

    root_logger = logging.getLogger()
    if root_logger.handlers:
        return  # Prevent duplicate handlers during reloads

    root_logger.setLevel(log_level)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setLevel(log_level)
    console_handler.setFormatter(formatter)

    file_handler = TimedRotatingFileHandler(
        filename=str(Path(log_dir) / "trading_bot.log"),
        when="midnight",
        interval=1,
        backupCount=7,
        encoding="utf-8",
        delay=False,
        utc=True,
    )
    file_handler.setLevel(log_level)
    file_handler.setFormatter(formatter)

    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """
    Retrieve a module-specific logger.

    Args:
        name: Optional logger name. If omitted, returns the root logger.

    Returns:
        logging.Logger: Configured logger instance.
    """
    return logging.getLogger(name)

