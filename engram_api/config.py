"""Configuration helpers for Engram.

Public, environment-variable based configuration. Secrets should be injected
by your runtime (shell, systemd, launchd, Docker secrets, a secret manager, etc.) and
not committed to the repository.
"""
from __future__ import annotations

import os


def get_qdrant_config() -> tuple[str, str]:
    """Return (qdrant_url, collection_name) from environment variables."""
    return (
        os.environ.get("QDRANT_URL", "http://localhost:6333"),
        os.environ.get("QDRANT_COLLECTION", "engram"),
    )


def is_engram_disabled() -> bool:
    """Return True when ENGRAM_DISABLED is set to a non-empty, non-zero value."""
    value = os.environ.get("ENGRAM_DISABLED", "")
    return bool(value and value != "0")
