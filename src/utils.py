"""Small shared helpers: logging, seeding, JSON I/O and timers."""

from __future__ import annotations

import json
import logging
import os
import random
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np

_LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_DATE_FORMAT = "%H:%M:%S"


def get_logger(name: str = "malware") -> logging.Logger:
    """Return a configured console logger without duplicate handlers."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def set_global_seed(seed: int) -> None:
    """Seed Python and NumPy for reproducible data generation and splits.

    scikit-learn/XGBoost receive ``random_state`` explicitly where relevant.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def ensure_dir(path: Path) -> Path:
    """Create ``path`` (and parents) and return it."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def _json_default(obj: Any) -> Any:
    """Make NumPy scalars/arrays JSON serialisable."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj)!r} is not JSON serialisable")


def save_json(payload: Any, path: Path, indent: int = 2) -> Path:
    """Write ``payload`` as UTF-8 JSON, creating parent directories."""
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=indent, ensure_ascii=False, default=_json_default)
    return path


def load_json(path: Path) -> Any:
    """Read a UTF-8 JSON document."""
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


@contextmanager
def timer(label: str, logger: logging.Logger | None = None) -> Iterator[None]:
    """Log the wall-clock duration of a block."""
    log = logger or get_logger()
    started = time.perf_counter()
    log.info("%s ...", label)
    try:
        yield
    finally:
        elapsed = time.perf_counter() - started
        log.info("%s done in %.2fs", label, elapsed)


def human_int(value: int | float) -> str:
    """Format an integer with thousands separators."""
    return f"{int(value):,}"
