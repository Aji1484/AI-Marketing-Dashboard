"""SQLite accounts, password hashing, saved studies, and per-user preferences."""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

DATABASE_PATH = Path(__file__).with_name("workbench.sqlite3")
GUEST_EMAIL = "guest@local"
PBKDF2_ITERATIONS = 310_000


@contextmanager
def _connect(
    database_path: str | Path = DATABASE_PATH,
) -> Iterator[sqlite3.Connection]:
    connection = sqlite3.connect(database_path, timeout=15)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def _table_exists(connection: sqlite3.Connection, name: str) -> bool:
    return (
        connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            (name,),
        ).fetchone()
        is not None
    )


def initialize_database(database_path: str | Path = DATABASE_PATH) -> None:
    """Create current tables and migrate legacy shared rows to the guest account."""
    with _connect(database_path) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_hash TEXT,
                password_salt TEXT,
                is_guest INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            )
            """
        )
        connection.execute(
            """
            INSERT OR IGNORE INTO users (id, email, is_guest)
            VALUES (1, ?, 1)
            """,
            (GUEST_EMAIL,),
        )
        guest_id = int(
            connection.execute(
                "SELECT id FROM users WHERE email = ?",
                (GUEST_EMAIL,),
            ).fetchone()["id"]
        )

        if _table_exists(connection, "saved_studies"):
            columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(saved_studies)")
            }
            if "user_id" not in columns:
                connection.execute("ALTER TABLE saved_studies RENAME TO saved_studies_legacy")
                _create_saved_studies(connection)
                connection.execute(
                    """
                    INSERT OR IGNORE INTO saved_studies (
                        id, user_id, study_name, original_filename,
                        content_sha256, csv_data, uploaded_at
                    )
                    SELECT id, ?, study_name, original_filename,
                           content_sha256, csv_data, uploaded_at
                    FROM saved_studies_legacy
                    """,
                    (guest_id,),
                )
                connection.execute("DROP TABLE saved_studies_legacy")
        else:
            _create_saved_studies(connection)

        if _table_exists(connection, "user_preferences"):
            columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(user_preferences)")
            }
            if "user_id" not in columns:
                connection.execute(
                    "ALTER TABLE user_preferences RENAME TO user_preferences_legacy"
                )
                _create_user_preferences(connection)
                connection.execute(
                    """
                    INSERT OR IGNORE INTO user_preferences (
                        user_id, preference_key, preference_value, updated_at
                    )
                    SELECT ?, preference_key, preference_value, updated_at
                    FROM user_preferences_legacy
                    """,
                    (guest_id,),
                )
                connection.execute("DROP TABLE user_preferences_legacy")
        else:
            _create_user_preferences(connection)


def _create_saved_studies(connection: sqlite3.Connection) -> None:
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS saved_studies (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            study_name TEXT NOT NULL,
            original_filename TEXT NOT NULL,
            content_sha256 TEXT NOT NULL,
            csv_data BLOB NOT NULL,
            uploaded_at TEXT NOT NULL DEFAULT (datetime('now')),
            UNIQUE(user_id, content_sha256)
        )
        """
    )


def _create_user_preferences(connection: sqlite3.Connection) -> None:
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS user_preferences (
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            preference_key TEXT NOT NULL,
            preference_value TEXT NOT NULL,
            updated_at TEXT NOT NULL DEFAULT (datetime('now')),
            PRIMARY KEY (user_id, preference_key)
        )
        """
    )


def _user_record(row: sqlite3.Row | None) -> dict | None:
    if row is None:
        return None
    return {
        "id": int(row["id"]),
        "email": str(row["email"]),
        "is_guest": bool(row["is_guest"]),
    }


def create_account(
    email: str,
    password: str,
    database_path: str | Path = DATABASE_PATH,
) -> dict:
    """Create an account using salted PBKDF2-HMAC-SHA256 password storage."""
    normalized_email = email.strip().casefold()
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", normalized_email):
        raise ValueError("Enter a valid email address.")
    if len(password) < 8:
        raise ValueError("Password must contain at least 8 characters.")
    if normalized_email == GUEST_EMAIL:
        raise ValueError("That email address is reserved.")
    initialize_database(database_path)
    salt = secrets.token_bytes(16)
    password_hash = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS
    ).hex()
    try:
        with _connect(database_path) as connection:
            cursor = connection.execute(
                """
                INSERT INTO users (email, password_hash, password_salt, is_guest)
                VALUES (?, ?, ?, 0)
                """,
                (normalized_email, password_hash, salt.hex()),
            )
            user_id = int(cursor.lastrowid)
    except sqlite3.IntegrityError as error:
        raise ValueError("An account with that email already exists.") from error
    return {"id": user_id, "email": normalized_email, "is_guest": False}


def authenticate(
    email: str,
    password: str,
    database_path: str | Path = DATABASE_PATH,
) -> dict | None:
    """Authenticate an account without exposing stored password hashes."""
    initialize_database(database_path)
    with _connect(database_path) as connection:
        row = connection.execute(
            """
            SELECT id, email, password_hash, password_salt, is_guest
            FROM users
            WHERE email = ? COLLATE NOCASE AND is_guest = 0
            """,
            (email.strip(),),
        ).fetchone()
    if row is None or not row["password_hash"] or not row["password_salt"]:
        return None
    candidate = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(row["password_salt"]),
        PBKDF2_ITERATIONS,
    ).hex()
    if not hmac.compare_digest(candidate, row["password_hash"]):
        return None
    return _user_record(row)


def get_guest_user(database_path: str | Path = DATABASE_PATH) -> dict:
    initialize_database(database_path)
    with _connect(database_path) as connection:
        return _user_record(
            connection.execute(
                "SELECT id, email, is_guest FROM users WHERE email = ?",
                (GUEST_EMAIL,),
            ).fetchone()
        )


def save_study(
    study_name: str,
    original_filename: str,
    csv_data: bytes,
    user_id: int = 1,
    database_path: str | Path = DATABASE_PATH,
) -> int:
    """Persist an uploaded study within the owner's account."""
    initialize_database(database_path)
    digest = hashlib.sha256(csv_data).hexdigest()
    with _connect(database_path) as connection:
        connection.execute(
            """
            INSERT INTO saved_studies (
                user_id, study_name, original_filename, content_sha256, csv_data
            ) VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(user_id, content_sha256) DO UPDATE SET
                study_name = excluded.study_name,
                original_filename = excluded.original_filename
            """,
            (
                user_id,
                study_name.strip() or Path(original_filename).stem or "Uploaded study",
                Path(original_filename).name,
                digest,
                sqlite3.Binary(csv_data),
            ),
        )
        study = connection.execute(
            """
            SELECT id FROM saved_studies
            WHERE user_id = ? AND content_sha256 = ?
            """,
            (user_id, digest),
        ).fetchone()
        if study is None:
            raise RuntimeError("The uploaded study could not be persisted.")
        return int(study["id"])


def list_studies(
    user_id: int = 1, database_path: str | Path = DATABASE_PATH
) -> list[dict]:
    """Return only the current user's study metadata, newest first."""
    initialize_database(database_path)
    with _connect(database_path) as connection:
        rows = connection.execute(
            """
            SELECT id, study_name, original_filename, uploaded_at
            FROM saved_studies
            WHERE user_id = ?
            ORDER BY uploaded_at DESC, id DESC
            """,
            (user_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def load_study(
    study_id: int,
    user_id: int = 1,
    database_path: str | Path = DATABASE_PATH,
) -> dict | None:
    """Load study bytes only when the requested study belongs to this user."""
    initialize_database(database_path)
    with _connect(database_path) as connection:
        row = connection.execute(
            """
            SELECT id, study_name, original_filename, uploaded_at, csv_data
            FROM saved_studies
            WHERE id = ? AND user_id = ?
            """,
            (study_id, user_id),
        ).fetchone()
    return dict(row) if row is not None else None


def get_preference(
    key: str,
    default: str | None = None,
    user_id: int = 1,
    database_path: str | Path = DATABASE_PATH,
) -> str | None:
    """Read one preference belonging to an account."""
    initialize_database(database_path)
    with _connect(database_path) as connection:
        row = connection.execute(
            """
            SELECT preference_value FROM user_preferences
            WHERE user_id = ? AND preference_key = ?
            """,
            (user_id, key),
        ).fetchone()
    return str(row["preference_value"]) if row is not None else default


def set_preference(
    key: str,
    value: str,
    user_id: int = 1,
    database_path: str | Path = DATABASE_PATH,
) -> None:
    """Insert or update one account preference."""
    initialize_database(database_path)
    with _connect(database_path) as connection:
        connection.execute(
            """
            INSERT INTO user_preferences (user_id, preference_key, preference_value)
            VALUES (?, ?, ?)
            ON CONFLICT(user_id, preference_key) DO UPDATE SET
                preference_value = excluded.preference_value,
                updated_at = datetime('now')
            """,
            (user_id, key, value),
        )
