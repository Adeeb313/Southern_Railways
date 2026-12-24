"""
utils/logging_utils.py
=======================
One rotating log file for the whole app, plus a console handler. Import
get_logger(__name__) from anywhere in the app for a consistently configured
logger. Technical error detail always goes here even when the UI shows a
short, friendly message.
"""

from __future__ import annotations

import logging
import os
from logging.handlers import RotatingFileHandler

import config

_CONFIGURED = False


def _configure_root() -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return

    os.makedirs(config.LOG_DIR, exist_ok=True)
    log_path = os.path.join(config.LOG_DIR, "app.log")

    root = logging.getLogger("railway_app")
    root.setLevel(logging.DEBUG)

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(name)-28s | %(message)s")

    fh = RotatingFileHandler(log_path, maxBytes=5 * 1024 * 1024,
                             backupCount=3, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    root.addHandler(fh)

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    root.addHandler(ch)

    root.propagate = False
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    _configure_root()
    return logging.getLogger(f"railway_app.{name}")
