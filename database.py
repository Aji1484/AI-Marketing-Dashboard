"""SQLite persistence for visitor-isolated marketing analysis workspaces."""

from __future__ import annotations

import base64
import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

DB_PATH = Path(__file__).resolve().parent / "workbench.sqlite3"
DATABASE_PATH = DB_PATH
DEFAULT_WORKSPACE_NAME = "Default Sample Study"
LEGACY_SESSION_ID = "legacy-shared"
BACKUP_VERSION = 1


@contextmanager
def _connect(database_path: str | Path = DB_PATH) -> Iterator[sqlite3.Connection]:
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
    return connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        (name,),
    ).fetchone() is not None


def _create_workspaces(connection: sqlite3.Connection, table: str = "workspaces") -> None:
    connection.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {table} (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            name TEXT NOT NULL,
            source_name TEXT NOT NULL DEFAULT 'generated',
            csv_data BLOB,
            currency TEXT NOT NULL DEFAULT 'USD ($)',
            filters_json TEXT NOT NULL DEFAULT '{{}}',
            mapping_json TEXT NOT NULL DEFAULT '{{}}',
            created_at TEXT NOT NULL DEFAULT (datetime('now')),
            updated_at TEXT NOT NULL DEFAULT (datetime('now')),
            UNIQUE(session_id, name COLLATE NOCASE)
        )
        """
    )


def _create_preferences(
    connection: sqlite3.Connection, table: str = "preferences"
) -> None:
    connection.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {table} (
            session_id TEXT NOT NULL,
            preference_key TEXT NOT NULL,
            preference_value TEXT NOT NULL,
            updated_at TEXT NOT NULL DEFAULT (datetime('now')),
            PRIMARY KEY (session_id, preference_key)
        )
        """
    )


def _legacy_workspace_name(
    connection: sqlite3.Connection, name: str, session_id: str = LEGACY_SESSION_ID
) -> str:
    base = name.strip() or "Imported Study"
    candidate, number = base, 2
    while connection.execute(
        """
        SELECT 1 FROM workspaces
        WHERE session_id = ? AND name = ? COLLATE NOCASE
        """,
        (session_id, candidate),
    ).fetchone():
        candidate = f"{base} ({number})"
        number += 1
    return candidate


def _migrate_workspaces(connection: sqlite3.Connection) -> None:
    if not _table_exists(connection, "workspaces"):
        _create_workspaces(connection)
        return
    columns = {
        row["name"] for row in connection.execute("PRAGMA table_info(workspaces)")
    }
    if "session_id" in columns:
        _create_workspaces(connection)
        return

    connection.execute("ALTER TABLE workspaces RENAME TO workspaces_legacy")
    _create_workspaces(connection)
    legacy_columns = {
        row["name"]
        for row in connection.execute("PRAGMA table_info(workspaces_legacy)")
    }
    if {"name", "csv_data"}.issubset(legacy_columns):
        rows = connection.execute("SELECT * FROM workspaces_legacy ORDER BY id").fetchall()
        for row in rows:
            keys = set(row.keys())
            source_name = str(row["source_name"]) if "source_name" in keys else "legacy.csv"
            csv_data = row["csv_data"]
            if isinstance(csv_data, str):
                csv_data = csv_data.encode("utf-8")
            filters = str(row["filters_json"]) if "filters_json" in keys else "{}"
            mapping = str(row["mapping_json"]) if "mapping_json" in keys else "{}"
            currency = str(row["currency"]) if "currency" in keys else "USD ($)"
            created = str(row["created_at"]) if "created_at" in keys else None
            updated = str(row["updated_at"]) if "updated_at" in keys else None
            name = _legacy_workspace_name(connection, str(row["name"]))
            connection.execute(
                """
                INSERT INTO workspaces (
                    session_id, name, source_name, csv_data, currency,
                    filters_json, mapping_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, COALESCE(?, datetime('now')),
                          COALESCE(?, datetime('now')))
                """,
                (
                    LEGACY_SESSION_ID,
                    name,
                    source_name,
                    csv_data,
                    currency,
                    filters,
                    mapping,
                    created,
                    updated,
                ),
            )
    connection.execute("DROP TABLE workspaces_legacy")


def _migrate_preferences(connection: sqlite3.Connection) -> None:
    if not _table_exists(connection, "preferences"):
        _create_preferences(connection)
        return
    columns = {
        row["name"] for row in connection.execute("PRAGMA table_info(preferences)")
    }
    if "session_id" in columns:
        _create_preferences(connection)
        return

    connection.execute("ALTER TABLE preferences RENAME TO preferences_legacy")
    _create_preferences(connection)
    legacy_columns = {
        row["name"]
        for row in connection.execute("PRAGMA table_info(preferences_legacy)")
    }
    if {"key", "value"}.issubset(legacy_columns):
        connection.execute(
            """
            INSERT OR REPLACE INTO preferences (
                session_id, preference_key, preference_value
            )
            SELECT ?, key, value FROM preferences_legacy
            """,
            (LEGACY_SESSION_ID,),
        )
    connection.execute("DROP TABLE preferences_legacy")


def _migrate_old_accounts(connection: sqlite3.Connection) -> None:
    if _table_exists(connection, "user_preferences"):
        columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(user_preferences)")
        }
        if {"preference_key", "preference_value"}.issubset(columns):
            rows = connection.execute(
                "SELECT preference_key, preference_value FROM user_preferences "
                + ("WHERE user_id = 1 " if "user_id" in columns else "")
            ).fetchall()
            connection.executemany(
                """
                INSERT OR REPLACE INTO preferences (
                    session_id, preference_key, preference_value
                ) VALUES (?, ?, ?)
                """,
                [
                    (LEGACY_SESSION_ID, row["preference_key"], row["preference_value"])
                    for row in rows
                ],
            )

    if _table_exists(connection, "saved_studies"):
        columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(saved_studies)")
        }
        if {"study_name", "csv_data"}.issubset(columns):
            rows = connection.execute("SELECT * FROM saved_studies ORDER BY id").fetchall()
            for row in rows:
                keys = set(row.keys())
                original_name = (
                    str(row["original_filename"])
                    if "original_filename" in keys
                    else "legacy.csv"
                )
                name = _legacy_workspace_name(connection, str(row["study_name"]))
                data = row["csv_data"]
                if isinstance(data, str):
                    data = data.encode("utf-8")
                connection.execute(
                    """
                    INSERT INTO workspaces (
                        session_id, name, source_name, csv_data
                    ) VALUES (?, ?, ?, ?)
                    """,
                    (LEGACY_SESSION_ID, name, original_name, data),
                )
    for table in ("user_preferences", "saved_studies", "users"):
        if _table_exists(connection, table):
            connection.execute(f"DROP TABLE {table}")


def _ensure_default_workspace(
    connection: sqlite3.Connection, session_id: str
) -> int:
    connection.execute(
        """
        INSERT OR IGNORE INTO workspaces (session_id, name, source_name, currency)
        VALUES (?, ?, 'generated', 'USD ($)')
        """,
        (session_id, DEFAULT_WORKSPACE_NAME),
    )
    default_row = connection.execute(
        """
        SELECT id FROM workspaces
        WHERE session_id = ? AND name = ? COLLATE NOCASE
        """,
        (session_id, DEFAULT_WORKSPACE_NAME),
    ).fetchone()
    if default_row is None:
        raise RuntimeError("Could not create the default sample workspace.")
    default_id = int(default_row["id"])
    connection.execute(
        """
        INSERT OR IGNORE INTO preferences (session_id, preference_key, preference_value)
        VALUES (?, 'active_workspace_id', ?)
        """,
        (session_id, str(default_id)),
    )
    connection.execute(
        """
        INSERT OR IGNORE INTO preferences (session_id, preference_key, preference_value)
        VALUES (?, 'currency', 'USD ($)')
        """,
        (session_id,),
    )
    return default_id


def initialize_database(
    database_path: str | Path = DB_PATH,
    session_id: str | None = None,
) -> None:
    """Create/migrate storage and seed a default project for the visitor."""
    with _connect(database_path) as connection:
        _migrate_workspaces(connection)
        _migrate_preferences(connection)
        _migrate_old_accounts(connection)
        if session_id is not None:
            _ensure_default_workspace(connection, session_id)


def init_db(session_id: str | None = None) -> None:
    initialize_database(session_id=session_id)


def list_workspaces(
    database_path: str | Path = DB_PATH,
    session_id: str = LEGACY_SESSION_ID,
) -> list[dict[str, Any]]:
    initialize_database(database_path, session_id)
    with _connect(database_path) as connection:
        rows = connection.execute(
            """
            SELECT id, session_id, name, source_name, currency, created_at, updated_at
            FROM workspaces WHERE session_id = ?
            ORDER BY id
            """,
            (session_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def get_workspaces(session_id: str = LEGACY_SESSION_ID) -> list[dict[str, Any]]:
    return list_workspaces(session_id=session_id)


def get_workspace(
    workspace_id: int | str,
    database_path: str | Path = DB_PATH,
    session_id: str = LEGACY_SESSION_ID,
) -> dict[str, Any] | None:
    initialize_database(database_path, session_id)
    with _connect(database_path) as connection:
        if isinstance(workspace_id, int):
            row = connection.execute(
                "SELECT * FROM workspaces WHERE id = ? AND session_id = ?",
                (workspace_id, session_id),
            ).fetchone()
        else:
            row = connection.execute(
                "SELECT * FROM workspaces WHERE name = ? AND session_id = ?",
                (workspace_id, session_id),
            ).fetchone()
    return dict(row) if row is not None else None


def load_workspace(
    name: str, session_id: str = LEGACY_SESSION_ID
) -> dict[str, Any] | None:
    initialize_database(session_id=session_id)
    with _connect() as connection:
        row = connection.execute(
            "SELECT * FROM workspaces WHERE name = ? AND session_id = ?",
            (name, session_id),
        ).fetchone()
    if row is None:
        return None
    result = dict(row)
    try:
        result["filters"] = json.loads(result.get("filters_json") or "{}")
    except json.JSONDecodeError:
        result["filters"] = {}
    return result


def save_workspace(
    name: str,
    csv_data: str,
    currency: str = "USD ($)",
    filters: dict[str, Any] | None = None,
    session_id: str = LEGACY_SESSION_ID,
) -> None:
    initialize_database(session_id=session_id)
    existing = load_workspace(name, session_id)
    if existing is None:
        create_workspace(
            session_id,
            name,
            csv_data.encode("utf-8"),
            currency,
            filters or {},
            source_file=f"{name}.csv",
        )
    else:
        update_workspace(
            int(existing["id"]),
            currency=currency,
            filters=filters or {},
            csv_data=csv_data.encode("utf-8"),
            replace_dataset=True,
            session_id=session_id,
        )


def create_workspace(
    session_id: str | None = None,
    name: str | None = None,
    csv_data: bytes | str | None = None,
    currency: str = "USD ($)",
    filters: dict[str, Any] | None = None,
    source_file: str | dict[str, Any] | None = None,
    mapping: dict[str, Any] | str | Path | None = None,
    database_path: str | Path = DB_PATH,
    *,
    source_name: str | None = None,
) -> int:
    """Create a workspace with session-first and legacy argument compatibility."""
    legacy_call = (
        isinstance(source_file, dict)
        or isinstance(mapping, (str, Path))
        or (
            source_file is None
            and name is not None
            and bool(Path(name).suffix)
        )
    )
    if legacy_call:
        legacy_name, legacy_source = session_id, name
        if isinstance(mapping, (str, Path)):
            database_path = mapping
            mapping = source_file if isinstance(source_file, dict) else None
        elif isinstance(source_file, dict):
            mapping = source_file
        session_id = LEGACY_SESSION_ID
        name = legacy_name
        source_file = legacy_source
    elif source_file is None:
        source_file = source_name

    session_id = str(session_id or LEGACY_SESSION_ID)
    if source_file is None:
        source_file = source_name
    clean_name = str(name or "").strip()
    if not clean_name:
        raise ValueError("Enter a name for this workspace.")
    if clean_name.casefold() == DEFAULT_WORKSPACE_NAME.casefold():
        raise ValueError(f"{DEFAULT_WORKSPACE_NAME} is reserved.")
    if isinstance(csv_data, str):
        csv_data = csv_data.encode("utf-8")
    source_name = str(source_file or f"{clean_name}.csv")
    initialize_database(database_path, session_id)
    with _connect(database_path) as connection:
        if connection.execute(
            """
            SELECT 1 FROM workspaces
            WHERE session_id = ? AND name = ? COLLATE NOCASE
            """,
            (session_id, clean_name),
        ).fetchone():
            raise ValueError(f"A workspace named '{clean_name}' already exists.")
        cursor = connection.execute(
            """
            INSERT INTO workspaces (
                session_id, name, source_name, csv_data, currency,
                filters_json, mapping_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session_id,
                clean_name,
                Path(source_name).name,
                sqlite3.Binary(csv_data) if csv_data is not None else None,
                currency,
                json.dumps(filters or {}),
                json.dumps(mapping if isinstance(mapping, dict) else {}),
            ),
        )
        return int(cursor.lastrowid)


def update_workspace(
    workspace_id: int,
    *,
    currency: str | None = None,
    filters: dict[str, Any] | None = None,
    mapping: dict[str, Any] | None = None,
    source_name: str | None = None,
    csv_data: bytes | str | None = None,
    replace_dataset: bool = False,
    database_path: str | Path = DB_PATH,
    session_id: str = LEGACY_SESSION_ID,
) -> None:
    initialize_database(database_path, session_id)
    assignments = ["updated_at = datetime('now')"]
    values: list[Any] = []
    for column, value in (
        ("currency", currency),
        ("filters_json", json.dumps(filters) if filters is not None else None),
        ("mapping_json", json.dumps(mapping) if mapping is not None else None),
        ("source_name", Path(source_name).name if source_name else None),
    ):
        if value is not None:
            assignments.append(f"{column} = ?")
            values.append(value)
    if replace_dataset:
        if isinstance(csv_data, str):
            csv_data = csv_data.encode("utf-8")
        assignments.append("csv_data = ?")
        values.append(sqlite3.Binary(csv_data) if csv_data is not None else None)
    values.extend([workspace_id, session_id])
    with _connect(database_path) as connection:
        cursor = connection.execute(
            f"""
            UPDATE workspaces SET {', '.join(assignments)}
            WHERE id = ? AND session_id = ?
            """,
            values,
        )
        if cursor.rowcount == 0:
            raise ValueError("The selected workspace does not exist in this session.")


def rename_workspace(
    session_id: str | int | None = None,
    identifier: int | str | None = None,
    new_name: str | Path | None = None,
    database_path: str | Path = DB_PATH,
    **legacy_keywords: Any,
) -> None:
    """Rename a project; also accepts the prior (workspace_id, name, db_path) form."""
    if session_id is None:
        session_id = legacy_keywords.pop("workspace_id", None)
    if identifier is None:
        identifier = legacy_keywords.pop("name", None)
    if legacy_keywords:
        raise TypeError(f"Unexpected arguments: {', '.join(legacy_keywords)}")
    if session_id is None or identifier is None:
        raise TypeError("A session/workspace identifier and project name are required.")
    if isinstance(session_id, int):
        workspace_id = session_id
        project_name = str(identifier)
        if isinstance(new_name, Path) or (
            isinstance(new_name, str) and ("/" in new_name or "\\" in new_name)
        ):
            database_path = new_name
        owner = LEGACY_SESSION_ID
    else:
        owner = session_id
        if not isinstance(identifier, int):
            raise TypeError("The project identifier must be an integer.")
        if new_name is None:
            raise TypeError("A new workspace name is required.")
        workspace_id = identifier
        project_name = str(new_name)
    clean_name = project_name.strip()
    if not clean_name:
        raise ValueError("Enter a workspace name.")
    if clean_name.casefold() == DEFAULT_WORKSPACE_NAME.casefold():
        raise ValueError(f"{DEFAULT_WORKSPACE_NAME} is reserved.")
    initialize_database(database_path, owner)
    with _connect(database_path) as connection:
        row = connection.execute(
            "SELECT name FROM workspaces WHERE id = ? AND session_id = ?",
            (workspace_id, owner),
        ).fetchone()
        if row is None:
            raise ValueError("The selected workspace does not exist in this session.")
        if row["name"].casefold() == DEFAULT_WORKSPACE_NAME.casefold():
            raise ValueError("The default sample workspace cannot be renamed.")
        duplicate = connection.execute(
            """
            SELECT 1 FROM workspaces
            WHERE session_id = ? AND name = ? COLLATE NOCASE AND id != ?
            """,
            (owner, clean_name, workspace_id),
        ).fetchone()
        if duplicate:
            raise ValueError(f"A workspace named '{clean_name}' already exists.")
        connection.execute(
            """
            UPDATE workspaces SET name = ?, updated_at = datetime('now')
            WHERE id = ? AND session_id = ?
            """,
            (clean_name, workspace_id, owner),
        )


def delete_workspace(
    workspace_id: int | str,
    database_path: str | Path = DB_PATH,
    session_id: str = LEGACY_SESSION_ID,
) -> None:
    initialize_database(database_path, session_id)
    with _connect(database_path) as connection:
        lookup_column = "id" if isinstance(workspace_id, int) else "name"
        row = connection.execute(
            f"SELECT id, name FROM workspaces WHERE {lookup_column} = ? AND session_id = ?",
            (workspace_id, session_id),
        ).fetchone()
        if row is None:
            raise ValueError("The selected workspace does not exist in this session.")
        if row["name"].casefold() == DEFAULT_WORKSPACE_NAME.casefold():
            raise ValueError("The default sample workspace cannot be deleted.")
        connection.execute(
            "DELETE FROM workspaces WHERE id = ? AND session_id = ?",
            (int(row["id"]), session_id),
        )
        connection.execute(
            """
            DELETE FROM preferences
            WHERE session_id = ? AND preference_key = 'active_workspace_id'
              AND preference_value = ?
            """,
            (session_id, str(row["id"])),
        )


def set_preference(
    key: str,
    value: str,
    session_id: str = LEGACY_SESSION_ID,
    database_path: str | Path = DB_PATH,
) -> None:
    initialize_database(database_path, session_id)
    with _connect(database_path) as connection:
        connection.execute(
            """
            INSERT INTO preferences (session_id, preference_key, preference_value)
            VALUES (?, ?, ?)
            ON CONFLICT(session_id, preference_key) DO UPDATE SET
                preference_value = excluded.preference_value,
                updated_at = datetime('now')
            """,
            (session_id, key, str(value)),
        )


def get_preference(
    key: str,
    default: str = "",
    session_id: str = LEGACY_SESSION_ID,
    database_path: str | Path = DB_PATH,
) -> str:
    initialize_database(database_path, session_id)
    with _connect(database_path) as connection:
        row = connection.execute(
            """
            SELECT preference_value FROM preferences
            WHERE session_id = ? AND preference_key = ?
            """,
            (session_id, key),
        ).fetchone()
    return str(row["preference_value"]) if row else default


def export_workspace(
    workspace_id: int,
    database_path: str | Path = DB_PATH,
    session_id: str = LEGACY_SESSION_ID,
) -> bytes:
    workspace = get_workspace(workspace_id, database_path, session_id)
    if workspace is None:
        raise ValueError("The selected workspace does not exist in this session.")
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
    database_path: str | Path = DB_PATH,
    session_id: str = LEGACY_SESSION_ID,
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
        session_id=session_id,
        name=restored_name,
        source_file=str(item.get("source_name") or "restored.csv"),
        csv_data=csv_data,
        currency=str(item.get("currency") or "USD ($)"),
        filters=item.get("filters") if isinstance(item.get("filters"), dict) else {},
        mapping=item.get("mapping") if isinstance(item.get("mapping"), dict) else {},
        database_path=database_path,
    )
