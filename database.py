"""SQLite persistence for uploaded marketing studies and workspace preferences."""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

DATABASE_PATH = Path(__file__).with_name("workbench.sqlite3")


def _connect(database_path: str | Path = DATABASE_PATH) -> sqlite3.Connection:
    connection = sqlite3.connect(database_path, timeout=15)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database(database_path: str | Path = DATABASE_PATH) -> None:
    """Create persistent tables when first used."""
    with _connect(database_path) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS saved_studies (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                study_name TEXT NOT NULL,
                original_filename TEXT NOT NULL,
                content_sha256 TEXT NOT NULL UNIQUE,
                csv_data BLOB NOT NULL,
                uploaded_at TEXT NOT NULL DEFAULT (datetime('now'))
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS user_preferences (
                preference_key TEXT PRIMARY KEY,
                preference_value TEXT NOT NULL,
                updated_at TEXT NOT NULL DEFAULT (datetime('now'))
            )
            """
        )


def save_study(
    study_name: str,
    original_filename: str,
    csv_data: bytes,
    database_path: str | Path = DATABASE_PATH,
) -> int:
    """Persist an uploaded CSV, updating the name if identical bytes were saved."""
    initialize_database(database_path)
    digest = hashlib.sha256(csv_data).hexdigest()
    with _connect(database_path) as connection:
        connection.execute(
            """
            INSERT INTO saved_studies (
                study_name, original_filename, content_sha256, csv_data
            ) VALUES (?, ?, ?, ?)
            ON CONFLICT(content_sha256) DO UPDATE SET
                study_name = excluded.study_name,
                original_filename = excluded.original_filename
            """,
            (
                study_name.strip() or Path(original_filename).stem or "Uploaded study",
                Path(original_filename).name,
                digest,
                sqlite3.Binary(csv_data),
            ),
        )
        study = connection.execute(
            "SELECT id FROM saved_studies WHERE content_sha256 = ?",
            (digest,),
        ).fetchone()
        if study is None:
            raise RuntimeError("The uploaded study could not be persisted.")
        return int(study["id"])


def list_studies(database_path: str | Path = DATABASE_PATH) -> list[dict]:
    """Return saved study metadata, newest first."""
    initialize_database(database_path)
    with _connect(database_path) as connection:
        rows = connection.execute(
            """
            SELECT id, study_name, original_filename, uploaded_at
            FROM saved_studies
            ORDER BY uploaded_at DESC, id DESC
            """
        ).fetchall()
    return [dict(row) for row in rows]


def load_study(
    study_id: int, database_path: str | Path = DATABASE_PATH
) -> dict | None:
    """Load study metadata and original CSV bytes by identifier."""
    initialize_database(database_path)
    with _connect(database_path) as connection:
        row = connection.execute(
            """
            SELECT id, study_name, original_filename, uploaded_at, csv_data
            FROM saved_studies
            WHERE id = ?
            """,
            (study_id,),
        ).fetchone()
    return dict(row) if row is not None else None


def get_preference(
    key: str, default: str | None = None, database_path: str | Path = DATABASE_PATH
) -> str | None:
    """Read one persistent user preference."""
    initialize_database(database_path)
    with _connect(database_path) as connection:
        row = connection.execute(
            "SELECT preference_value FROM user_preferences WHERE preference_key = ?",
            (key,),
        ).fetchone()
    return str(row["preference_value"]) if row is not None else default


def set_preference(
    key: str,
    value: str,
    database_path: str | Path = DATABASE_PATH,
) -> None:
    """Insert or update one persistent user preference."""
    initialize_database(database_path)
    with _connect(database_path) as connection:
        connection.execute(
            """
            INSERT INTO user_preferences (preference_key, preference_value)
            VALUES (?, ?)
            ON CONFLICT(preference_key) DO UPDATE SET
                preference_value = excluded.preference_value,
                updated_at = datetime('now')
            """,
            (key, value),
        )
