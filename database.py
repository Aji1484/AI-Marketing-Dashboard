"""SQLite persistence for independent analyst workspaces and portable backups."""

from __future__ import annotations

import base64
import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

DATABASE_PATH = Path(__file__).with_name("workbench.sqlite3")
DEFAULT_WORKSPACE_NAME = "Default Sample Study"
BACKUP_VERSION = 1


@contextmanager
def _connect(
    database_path: str | Path = DATABASE_PATH,
) -> Iterator[sqlite3.Connection]:
    connection = sqlite3.connect(database_path, timeout=15)
    connection.row_factory = sqlite3.Row
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def _table_exists(connection: sqlite3.Connection, name: str) -> bool:
    return connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        (name,),
    ).fetchone() is not None


def _create_workspaces(connection: sqlite3.Connection) -> None:
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS workspaces (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL UNIQUE COLLATE NOCASE,
            source_name TEXT NOT NULL DEFAULT 'generated',
            csv_data BLOB,
            currency TEXT NOT NULL DEFAULT 'USD ($)',
            filters_json TEXT NOT NULL DEFAULT '{}',
            mapping_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL DEFAULT (datetime('now')),
            updated_at TEXT NOT NULL DEFAULT (datetime('now'))
        )
        """
    )


def initialize_database(database_path: str | Path = DATABASE_PATH) -> None:
    """Create workspace storage and migrate the prior account-based schema."""
    with _connect(database_path) as connection:
        _create_workspaces(connection)
        default = connection.execute(
            "SELECT id FROM workspaces WHERE name = ? COLLATE NOCASE",
            (DEFAULT_WORKSPACE_NAME,),
        ).fetchone()
        if default is None:
            connection.execute(
                """
                INSERT INTO workspaces (name, source_name)
                VALUES (?, 'generated')
                """,
                (DEFAULT_WORKSPACE_NAME,),
            )
        _migrate_legacy_data(connection)


def _migrate_legacy_data(connection: sqlite3.Connection) -> None:
    """Move prior saved studies/preferences into workspace records once."""
    if _table_exists(connection, "saved_studies"):
        columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(saved_studies)")
        }
        if {"study_name", "original_filename", "csv_data"}.issubset(columns):
            user_column = "user_id" in columns
            select_columns = "study_name, original_filename, csv_data"
            if user_column:
                select_columns += ", user_id"
            for row in connection.execute(
                f"SELECT {select_columns} FROM saved_studies ORDER BY id"
            ).fetchall():
                legacy_name = str(row["study_name"] or "Imported Study").strip()
                name = _unique_legacy_name(connection, legacy_name)
                connection.execute(
                    """
                    INSERT INTO workspaces (name, source_name, csv_data)
                    VALUES (?, ?, ?)
                    """,
                    (
                        name,
                        str(row["original_filename"] or "study.csv"),
                        row["csv_data"],
                    ),
                )

    if _table_exists(connection, "user_preferences"):
        preference_columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(user_preferences)")
        }
        if {"preference_key", "preference_value"}.issubset(preference_columns):
            where_clause = " WHERE user_id = 1" if "user_id" in preference_columns else ""
            preferences = connection.execute(
                "SELECT preference_key, preference_value FROM user_preferences"
                + where_clause
            ).fetchall()
            default_id = int(
                connection.execute(
                    "SELECT id FROM workspaces WHERE name = ? COLLATE NOCASE",
                    (DEFAULT_WORKSPACE_NAME,),
                ).fetchone()["id"]
            )
            filters = {}
            currency = None
            mapping = {}
            for row in preferences:
                key, value = row["preference_key"], row["preference_value"]
                if key == "currency":
                    currency = value
                elif key == "default_filters":
                    try:
                        filters = json.loads(value)
                    except (TypeError, json.JSONDecodeError):
                        filters = {}
                elif isinstance(key, str) and key.startswith("mapping:"):
                    try:
                        mapping = json.loads(value)
                    except (TypeError, json.JSONDecodeError):
                        mapping = {}
            connection.execute(
                """
                UPDATE workspaces
                SET currency = COALESCE(?, currency),
                    filters_json = ?, mapping_json = ?,
                    updated_at = datetime('now')
                WHERE id = ?
                """,
                (
                    currency,
                    json.dumps(filters),
                    json.dumps(mapping),
                    default_id,
                ),
            )

    for table in ("saved_studies", "user_preferences", "users"):
        if _table_exists(connection, table):
            connection.execute(f"DROP TABLE {table}")


def _unique_legacy_name(connection: sqlite3.Connection, base_name: str) -> str:
    name = base_name or "Imported Study"
    suffix = 2
    while connection.execute(
        "SELECT 1 FROM workspaces WHERE name = ? COLLATE NOCASE", (name,)
    ).fetchone():
        name = f"{base_name or 'Imported Study'} ({suffix})"
        suffix += 1
    return name


def list_workspaces(database_path: str | Path = DATABASE_PATH) -> list[dict]:
    initialize_database(database_path)
    with _connect(database_path) as connection:
        rows = connection.execute(
            """
            SELECT id, name, source_name, currency, created_at, updated_at
            FROM workspaces ORDER BY id
            """
        ).fetchall()
    return [dict(row) for row in rows]


def get_workspace(
    workspace_id: int, database_path: str | Path = DATABASE_PATH
) -> dict | None:
    initialize_database(database_path)
    with _connect(database_path) as connection:
        row = connection.execute(
            "SELECT * FROM workspaces WHERE id = ?", (workspace_id,)
        ).fetchone()
    return dict(row) if row is not None else None


def create_workspace(
    name: str,
    source_name: str,
    csv_data: bytes | None,
    currency: str,
    filters: dict | None = None,
    mapping: dict | None = None,
    database_path: str | Path = DATABASE_PATH,
) -> int:
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("Enter a name for this workspace.")
    if clean_name.casefold() == DEFAULT_WORKSPACE_NAME.casefold():
        raise ValueError(f"{DEFAULT_WORKSPACE_NAME} is reserved.")
    initialize_database(database_path)
    with _connect(database_path) as connection:
        duplicate = connection.execute(
            "SELECT 1 FROM workspaces WHERE name = ? COLLATE NOCASE",
            (clean_name,),
        ).fetchone()
        if duplicate:
            raise ValueError(f"A workspace named '{clean_name}' already exists.")
        cursor = connection.execute(
            """
            INSERT INTO workspaces (
                name, source_name, csv_data, currency, filters_json, mapping_json
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                clean_name,
                Path(source_name).name if source_name != "generated" else "generated",
                sqlite3.Binary(csv_data) if csv_data is not None else None,
                currency,
                json.dumps(filters or {}),
                json.dumps(mapping or {}),
            ),
        )
        return int(cursor.lastrowid)


def update_workspace(
    workspace_id: int,
    *,
    currency: str | None = None,
    filters: dict | None = None,
    mapping: dict | None = None,
    source_name: str | None = None,
    csv_data: bytes | None = None,
    replace_dataset: bool = False,
    database_path: str | Path = DATABASE_PATH,
) -> None:
    initialize_database(database_path)
    updates = ["updated_at = datetime('now')"]
    values: list[object] = []
    for column, value in [
        ("currency", currency),
        ("filters_json", json.dumps(filters) if filters is not None else None),
        ("mapping_json", json.dumps(mapping) if mapping is not None else None),
        ("source_name", Path(source_name).name if source_name else None),
    ]:
        if value is not None:
            updates.append(f"{column} = ?")
            values.append(value)
    if replace_dataset:
        updates.append("csv_data = ?")
        values.append(sqlite3.Binary(csv_data) if csv_data is not None else None)
    values.append(workspace_id)
    with _connect(database_path) as connection:
        cursor = connection.execute(
            f"UPDATE workspaces SET {', '.join(updates)} WHERE id = ?",
            values,
        )
        if cursor.rowcount == 0:
            raise ValueError("The selected workspace no longer exists.")


def rename_workspace(
    workspace_id: int, name: str, database_path: str | Path = DATABASE_PATH
) -> None:
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("Enter a workspace name.")
    if clean_name.casefold() == DEFAULT_WORKSPACE_NAME.casefold():
        raise ValueError(f"{DEFAULT_WORKSPACE_NAME} is reserved.")
    initialize_database(database_path)
    with _connect(database_path) as connection:
        row = connection.execute(
            "SELECT name FROM workspaces WHERE id = ?", (workspace_id,)
        ).fetchone()
        if row is None:
            raise ValueError("The selected workspace no longer exists.")
        if row["name"].casefold() == DEFAULT_WORKSPACE_NAME.casefold():
            raise ValueError("The default sample workspace cannot be renamed.")
        duplicate = connection.execute(
            """
            SELECT 1 FROM workspaces
            WHERE name = ? COLLATE NOCASE AND id != ?
            """,
            (clean_name, workspace_id),
        ).fetchone()
        if duplicate:
            raise ValueError(f"A workspace named '{clean_name}' already exists.")
        connection.execute(
            """
            UPDATE workspaces SET name = ?, updated_at = datetime('now')
            WHERE id = ?
            """,
            (clean_name, workspace_id),
        )


def delete_workspace(
    workspace_id: int, database_path: str | Path = DATABASE_PATH
) -> None:
    initialize_database(database_path)
    with _connect(database_path) as connection:
        row = connection.execute(
            "SELECT name FROM workspaces WHERE id = ?", (workspace_id,)
        ).fetchone()
        if row is None:
            raise ValueError("The selected workspace no longer exists.")
        if row["name"].casefold() == DEFAULT_WORKSPACE_NAME.casefold():
            raise ValueError("The default sample workspace cannot be deleted.")
        connection.execute("DELETE FROM workspaces WHERE id = ?", (workspace_id,))


def export_workspace(
    workspace_id: int, database_path: str | Path = DATABASE_PATH
) -> bytes:
    workspace = get_workspace(workspace_id, database_path)
    if workspace is None:
        raise ValueError("The selected workspace no longer exists.")
    dataset_bytes = workspace["csv_data"]
    source_name = workspace["source_name"]
    if dataset_bytes is None and source_name == "generated":
        sample_path = Path(__file__).with_name("social_media_marketing_data.csv")
        if sample_path.exists():
            dataset_bytes = sample_path.read_bytes()
            source_name = sample_path.name
    payload = {
        "format": "marketing-intelligence-workspace",
        "version": BACKUP_VERSION,
        "workspace": {
            "name": workspace["name"],
            "source_name": source_name,
            "currency": workspace["currency"],
            "filters": json.loads(workspace["filters_json"] or "{}"),
            "mapping": json.loads(workspace["mapping_json"] or "{}"),
            "dataset_base64": (
                base64.b64encode(dataset_bytes).decode("ascii")
                if dataset_bytes is not None
                else None
            ),
        },
    }
    return json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")


def restore_workspace(
    backup: bytes,
    name_override: str | None = None,
    database_path: str | Path = DATABASE_PATH,
) -> int:
    try:
        payload = json.loads(backup.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("The backup is not valid UTF-8 JSON.") from error
    if (
        not isinstance(payload, dict)
        or payload.get("format") != "marketing-intelligence-workspace"
        or payload.get("version") != BACKUP_VERSION
        or not isinstance(payload.get("workspace"), dict)
    ):
        raise ValueError("This file is not a supported workspace backup.")
    item = payload["workspace"]
    try:
        encoded = item.get("dataset_base64", item.get("csv_data_base64"))
        csv_data = base64.b64decode(encoded, validate=True) if encoded else None
    except (ValueError, TypeError) as error:
        raise ValueError("The backup contains invalid dataset data.") from error
    restored_name = name_override or str(item.get("name", "Restored Workspace"))
    if restored_name.casefold() == DEFAULT_WORKSPACE_NAME.casefold():
        restored_name = f"{DEFAULT_WORKSPACE_NAME} (Restored)"
    return create_workspace(
        restored_name,
        str(item.get("source_name") or "restored.csv"),
        csv_data,
        str(item.get("currency") or "USD ($)"),
        item.get("filters") if isinstance(item.get("filters"), dict) else {},
        item.get("mapping") if isinstance(item.get("mapping"), dict) else {},
        database_path,
    )


def sha256(data: bytes) -> str:
    """Return a stable digest useful to callers when deduplicating uploads."""
    return hashlib.sha256(data).hexdigest()
