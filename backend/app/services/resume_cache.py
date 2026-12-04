"""Persistent cache for structured resume profiles.

Only the SHA-256 digest and extracted profile are stored; original PDF files
are never persisted by this cache.
"""
from __future__ import annotations

import json
import logging
from contextlib import closing
import sqlite3
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_CACHE_DB = Path(__file__).resolve().parents[2] / "data" / "resume_profile_cache.sqlite3"
_CACHE_VERSION = 1


def _connect() -> sqlite3.Connection:
    _CACHE_DB.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(_CACHE_DB, timeout=10)
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS resume_profiles (
            file_sha256 TEXT NOT NULL,
            cache_version INTEGER NOT NULL,
            profile_json TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (file_sha256, cache_version)
        )
        """
    )
    return connection


def get_cached_profile(file_sha256: str) -> dict[str, Any] | None:
    """Return the cached profile for an exact file hash, if present."""
    try:
        with closing(_connect()) as connection:
            row = connection.execute(
                """
                SELECT profile_json
                FROM resume_profiles
                WHERE file_sha256 = ? AND cache_version = ?
                """,
                (file_sha256, _CACHE_VERSION),
            ).fetchone()
        if row is None:
            return None
        return json.loads(row[0])
    except (OSError, sqlite3.Error, json.JSONDecodeError):
        # Cache failures should never prevent a candidate from uploading a resume.
        logger.exception("[RESUME_CACHE] Could not read cached profile")
        return None


def cache_profile(file_sha256: str, profile: dict[str, Any]) -> None:
    """Persist a profile against its PDF digest without storing the PDF."""
    try:
        with closing(_connect()) as connection:
            with connection:
                connection.execute(
                """
                INSERT INTO resume_profiles (file_sha256, cache_version, profile_json)
                VALUES (?, ?, ?)
                ON CONFLICT(file_sha256, cache_version)
                DO UPDATE SET profile_json = excluded.profile_json,
                              created_at = CURRENT_TIMESTAMP
                """,
                    (
                        file_sha256,
                        _CACHE_VERSION,
                        json.dumps(profile, ensure_ascii=False),
                    ),
                )
    except (OSError, sqlite3.Error, TypeError, ValueError):
        # Cache failures should not turn a successful analysis into an API failure.
        logger.exception("[RESUME_CACHE] Could not save analyzed profile")
