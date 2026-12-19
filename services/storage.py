"""Safe JSON file storage helpers for persisting application data."""

from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def ensure_json_list_file(file_path: Path) -> None:
    """Ensure the parent directory exists and initialize an empty JSON list if missing."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    if not file_path.exists():
        write_json_list(file_path, [])


def read_json_list(file_path: Path) -> list[dict[str, Any]]:
    """Read a list of dictionaries from a JSON file safely.

    Creates the file as an empty list if missing, and returns an empty list
    if the file is empty or contains invalid JSON rather than crashing.
    """
    ensure_json_list_file(file_path)

    try:
        raw_text = file_path.read_text(encoding="utf-8").strip()
        if not raw_text:
            return []
        data = json.loads(raw_text)
        if not isinstance(data, list):
            logger.warning("Expected a JSON list in %s, got %s.", file_path, type(data).__name__)
            return []
        return [item for item in data if isinstance(item, dict)]
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Failed to read JSON file %s: %s", file_path, exc)
        return []


def write_json_list(file_path: Path, records: list[dict[str, Any]]) -> None:
    """Atomically write a list of dictionaries to a JSON file to prevent corruption."""
    if not isinstance(records, list):
        raise ValueError("Records written to JSON storage must be a list.")

    file_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{file_path.stem}_",
        suffix=".tmp",
        dir=str(file_path.parent),
    )
    temp_path = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(records, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, file_path)
    except Exception:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)
        raise
