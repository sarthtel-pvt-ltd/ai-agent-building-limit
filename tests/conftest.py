"""Shared pytest fixtures to isolate unit and UI tests from local .env files."""

from __future__ import annotations

from pathlib import Path

import pytest

from config import settings


@pytest.fixture(autouse=True)
def isolate_env_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent a developer's local .env file on disk from overriding test env vars."""
    monkeypatch.setattr(settings, "ENV_FILE", tmp_path / ".nonexistent.env")
