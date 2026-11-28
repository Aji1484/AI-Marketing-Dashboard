"""Visitor-isolated SQLite persistence for analysis workspaces."""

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


@contextmanager
def _connect(path: str | Path = DB_PATH) -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(path, timeout=15)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _exists(conn: sqlite3.Connection, table: str) -> bool:
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
    ).fetchone() is not None


def _create_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS workspaces (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            name TEXT NOT NULL,
            source_file TEXT NOT NULL DEFAULT 'generated',
            csv_data BLOB,
            currency TEXT NOT NULL DEFAULT 'USD ($)',
            filters_json TEXT NOT NULL DEFAULT '{}',
            mapping_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL DEFAULT (datetime('now')),
            updated_at TEXT NOT NULL DEFAULT (datetime('now')),
            UNIQUE(session_id, name COLLATE NOCASE)
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS preferences (
            session_id TEXT NOT NULL,
            key TEXT NOT NULL,
            value TEXT NOT NULL,
            updated_at TEXT NOT NULL DEFAULT (datetime('now')),
            PRIMARY KEY(session_id, key)
        )
        """
    )


def _unique_name(conn: sqlite3.Connection, session_id: str, original: str) -> str:
    base = original.strip() or "Imported Study"
    name, suffix = base, 2
    while conn.execute(
        "SELECT 1 FROM workspaces WHERE session_id=? AND name=? COLLATE NOCASE",
        (session_id, name),
    ).fetchone():
        name = f"{base} ({suffix})"
        suffix += 1
    return name


def _migrate_workspace_table(conn: sqlite3.Connection) -> None:
    if not _exists(conn, "workspaces"):
        return
    cols = {row["name"] for row in conn.execute("PRAGMA table_info(workspaces)")}
    if "session_id" in cols:
        if "source_file" not in cols and "source_name" in cols:
            conn.execute("ALTER TABLE workspaces RENAME COLUMN source_name TO source_file")
            cols.remove("source_name")
            cols.add("source_file")
        for column, declaration in (
            ("source_file", "TEXT NOT NULL DEFAULT 'generated'"),
            ("csv_data", "BLOB"),
            ("currency", "TEXT NOT NULL DEFAULT 'USD ($)'"),
            ("filters_json", "TEXT NOT NULL DEFAULT '{}'"),
            ("mapping_json", "TEXT NOT NULL DEFAULT '{}'"),
            ("created_at", "TEXT NOT NULL DEFAULT ''"),
            ("updated_at", "TEXT NOT NULL DEFAULT ''"),
        ):
            if column not in cols:
                conn.execute(f"ALTER TABLE workspaces ADD COLUMN {column} {declaration}")
        return
    conn.execute("ALTER TABLE workspaces RENAME TO workspaces_legacy")
    _create_schema(conn)
    old_cols = {row["name"] for row in conn.execute("PRAGMA table_info(workspaces_legacy)")}
    if {"name", "csv_data"}.issubset(old_cols):
        for row in conn.execute("SELECT * FROM workspaces_legacy ORDER BY id").fetchall():
            keys = set(row.keys())
            source = row["source_file"] if "source_file" in keys else (
                row["source_name"] if "source_name" in keys else "legacy.csv"
            )
            filters = row["filters_json"] if "filters_json" in keys else "{}"
            mapping = row["mapping_json"] if "mapping_json" in keys else "{}"
            currency = row["currency"] if "currency" in keys else "USD ($)"
            conn.execute(
                """
                INSERT INTO workspaces (
                    session_id,name,source_file,csv_data,currency,filters_json,
                    mapping_json,created_at,updated_at
                ) VALUES (?,?,?,?,?,?,?,COALESCE(?,datetime('now')),
                          COALESCE(?,datetime('now')))
                """,
                (
                    LEGACY_SESSION_ID,
                    _unique_name(conn, LEGACY_SESSION_ID, str(row["name"])),
                    str(source or "legacy.csv"),
                    row["csv_data"].encode("utf-8")
                    if isinstance(row["csv_data"], str)
                    else row["csv_data"],
                    currency,
                    filters,
                    mapping,
                    row["created_at"] if "created_at" in keys else None,
                    row["updated_at"] if "updated_at" in keys else None,
                ),
            )
    conn.execute("DROP TABLE workspaces_legacy")


def _migrate_preferences(conn: sqlite3.Connection) -> None:
    if not _exists(conn, "preferences"):
        return
    cols = {row["name"] for row in conn.execute("PRAGMA table_info(preferences)")}
    if "session_id" in cols:
        if "key" not in cols and "preference_key" in cols:
            conn.execute("ALTER TABLE preferences RENAME COLUMN preference_key TO key")
            cols.remove("preference_key")
            cols.add("key")
        if "value" not in cols and "preference_value" in cols:
            conn.execute("ALTER TABLE preferences RENAME COLUMN preference_value TO value")
            cols.remove("preference_value")
            cols.add("value")
        if "updated_at" not in cols:
            conn.execute(
                "ALTER TABLE preferences ADD COLUMN updated_at TEXT NOT NULL DEFAULT ''"
            )
        return
    conn.execute("ALTER TABLE preferences RENAME TO preferences_legacy")
    _create_schema(conn)
    cols = {row["name"] for row in conn.execute("PRAGMA table_info(preferences_legacy)")}
    if {"key", "value"}.issubset(cols):
        conn.execute(
            "INSERT OR REPLACE INTO preferences(session_id,key,value) "
            "SELECT ?,key,value FROM preferences_legacy",
            (LEGACY_SESSION_ID,),
        )
    conn.execute("DROP TABLE preferences_legacy")


def _migrate_account_tables(conn: sqlite3.Connection) -> None:
    if _exists(conn, "user_preferences"):
        cols = {row["name"] for row in conn.execute("PRAGMA table_info(user_preferences)")}
        if {"preference_key", "preference_value"}.issubset(cols):
            query = "SELECT preference_key,preference_value FROM user_preferences"
            if "user_id" in cols:
                query += " WHERE user_id=1"
            for row in conn.execute(query).fetchall():
                conn.execute(
                    "INSERT OR REPLACE INTO preferences(session_id,key,value) VALUES(?,?,?)",
                    (LEGACY_SESSION_ID, row["preference_key"], row["preference_value"]),
                )
    if _exists(conn, "saved_studies"):
        cols = {row["name"] for row in conn.execute("PRAGMA table_info(saved_studies)")}
        if {"study_name", "csv_data"}.issubset(cols):
            for row in conn.execute("SELECT * FROM saved_studies ORDER BY id").fetchall():
                keys = set(row.keys())
                original = row["original_filename"] if "original_filename" in keys else "legacy.csv"
                conn.execute(
                    """
                    INSERT INTO workspaces(session_id,name,source_file,csv_data)
                    VALUES(?,?,?,?)
                    """,
                    (
                        LEGACY_SESSION_ID,
                        _unique_name(conn, LEGACY_SESSION_ID, str(row["study_name"])),
                        str(original or "legacy.csv"),
                        row["csv_data"].encode("utf-8")
                        if isinstance(row["csv_data"], str)
                        else row["csv_data"],
                    ),
                )
    for table in ("user_preferences", "saved_studies", "users"):
        if _exists(conn, table):
            conn.execute(f"DROP TABLE {table}")


def _ensure_default(conn: sqlite3.Connection, session_id: str) -> int:
    conn.execute(
        """
        INSERT OR IGNORE INTO workspaces(session_id,name,source_file,currency)
        VALUES(?,?, 'generated', 'USD ($)')
        """,
        (session_id, DEFAULT_WORKSPACE_NAME),
    )
    row = conn.execute(
        "SELECT id FROM workspaces WHERE session_id=? AND name=? COLLATE NOCASE",
        (session_id, DEFAULT_WORKSPACE_NAME),
    ).fetchone()
    if row is None:
        raise RuntimeError("Could not initialize the visitor's default workspace.")
    identifier = int(row["id"])
    conn.executemany(
        "INSERT OR IGNORE INTO preferences(session_id,key,value) VALUES(?,?,?)",
        [
            (session_id, "active_workspace_id", str(identifier)),
            (session_id, "currency", "USD ($)"),
        ],
    )
    return identifier


def initialize_database(
    database_path: str | Path = DB_PATH, session_id: str | None = None
) -> None:
    with _connect(database_path) as conn:
        _migrate_workspace_table(conn)
        _create_schema(conn)
        _migrate_preferences(conn)
        _migrate_account_tables(conn)
        if session_id is not None:
            _ensure_default(conn, session_id)


def init_db(session_id: str | None = None) -> None:
    initialize_database(session_id=session_id)


def list_workspaces(
    database_path: str | Path = DB_PATH,
    session_id: str = LEGACY_SESSION_ID,
) -> list[dict[str, Any]]:
    initialize_database(database_path, session_id)
    with _connect(database_path) as conn:
        rows = conn.execute(
            "SELECT * FROM workspaces WHERE session_id=? ORDER BY id", (session_id,)
        ).fetchall()
    return [dict(row) for row in rows]


def get_workspaces(session_id: str = LEGACY_SESSION_ID) -> list[dict[str, Any]]:
    return list_workspaces(session_id=session_id)


def get_workspace(
    identifier: int | str,
    database_path: str | Path = DB_PATH,
    session_id: str = LEGACY_SESSION_ID,
) -> dict[str, Any] | None:
    initialize_database(database_path, session_id)
    column = "id" if isinstance(identifier, int) else "name"
    with _connect(database_path) as conn:
        row = conn.execute(
            f"SELECT * FROM workspaces WHERE {column}=? AND session_id=?",
            (identifier, session_id),
        ).fetchone()
    if row is None:
        return None
    result = dict(row)
    result["source_name"] = result["source_file"]
    result["file_name"] = result["source_file"]
    result["filters"] = _json_dict(result["filters_json"])
    return result


def load_workspace(
    identifier: int | str | None = None,
    session_id: str = LEGACY_SESSION_ID,
    database_path: str | Path = DB_PATH,
) -> dict[str, Any] | None:
    if identifier is None:
        identifier = DEFAULT_WORKSPACE_NAME
    return get_workspace(identifier, database_path, session_id)


def _json_dict(value: str | None) -> dict[str, Any]:
    try:
        parsed = json.loads(value or "{}")
        return parsed if isinstance(parsed, dict) else {}
    except (TypeError, json.JSONDecodeError):
        return {}


def create_workspace(
    session_id: str | None = None,
    name: str | None = None,
    csv_data: bytes | str | None = None,
    currency: str = "USD ($)",
    filters: dict[str, Any] | None = None,
    source_file: str | None = None,
    mapping: dict[str, Any] | None = None,
    database_path: str | Path = DB_PATH,
    *,
    source_name: str | None = None,
) -> int:
    """Create a session-owned workspace. Legacy (name, filename, data, currency) is supported."""
    if session_id is not None and name is not None and Path(name).suffix:
        legacy_name = session_id
        legacy_source_file = name
        legacy_mapping = source_file if isinstance(source_file, dict) else mapping
        legacy_path = mapping if isinstance(mapping, (str, Path)) else database_path
        session_id, name, source_file = (
            LEGACY_SESSION_ID,
            legacy_name,
            legacy_source_file,
        )
        mapping = legacy_mapping
        database_path = legacy_path
    owner = str(session_id or LEGACY_SESSION_ID)
    clean_name = str(name or "").strip()
    if not clean_name:
        raise ValueError("Enter a name for this workspace.")
    if clean_name.casefold() == DEFAULT_WORKSPACE_NAME.casefold():
        raise ValueError(f"{DEFAULT_WORKSPACE_NAME} is reserved.")
    if isinstance(csv_data, str):
        csv_data = csv_data.encode("utf-8")
    source = str(source_file or source_name or f"{clean_name}.csv")
    initialize_database(database_path, owner)
    with _connect(database_path) as conn:
        try:
            cursor = conn.execute(
                """
                INSERT INTO workspaces(
                    session_id,name,source_file,csv_data,currency,filters_json,mapping_json
                ) VALUES(?,?,?,?,?,?,?)
                """,
                (
                    owner, clean_name, Path(source).name,
                    sqlite3.Binary(csv_data) if csv_data is not None else None,
                    currency, json.dumps(filters or {}), json.dumps(mapping or {}),
                ),
            )
        except sqlite3.IntegrityError as error:
            raise ValueError(f"A workspace named '{clean_name}' already exists.") from error
        return int(cursor.lastrowid)


def save_workspace(
    name: str,
    csv_data: bytes | str = b"",
    currency: str = "USD ($)",
    filters: dict[str, Any] | None = None,
    source_file: str = "data.csv",
    session_id: str = LEGACY_SESSION_ID,
    database_path: str | Path = DB_PATH,
    **kwargs: Any,
) -> int:
    if isinstance(csv_data, str):
        csv_data = csv_data.encode("utf-8")
    existing = load_workspace(name, session_id, database_path)
    if existing is None:
        return create_workspace(
            session_id=session_id, name=name, csv_data=csv_data,
            currency=currency, filters=filters, source_file=source_file,
            mapping=kwargs.get("mapping"),
            database_path=database_path,
        )
    update_workspace(
        int(existing["id"]), session_id=session_id, csv_data=csv_data,
        currency=currency, filters=filters, source_file=source_file,
        replace_dataset=True, database_path=database_path,
    )
    return int(existing["id"])


def update_workspace(
    identifier: int | str,
    name: str | None = None,
    csv_data: bytes | str | None = None,
    currency: str | None = None,
    filters: dict[str, Any] | None = None,
    source_file: str | None = None,
    session_id: str = LEGACY_SESSION_ID,
    database_path: str | Path = DB_PATH,
    mapping: dict[str, Any] | None = None,
    replace_dataset: bool = False,
    **kwargs: Any,
) -> None:
    existing = get_workspace(identifier, database_path, session_id)
    if existing is None:
        raise ValueError("The selected workspace does not exist in this session.")
    fields, values = [], []
    for column, value in (
        ("name", name),
        ("currency", currency),
        ("filters_json", json.dumps(filters) if filters is not None else None),
        ("mapping_json", json.dumps(mapping) if mapping is not None else None),
        ("source_file", source_file),
    ):
        if value is not None:
            fields.append(f"{column}=?")
            values.append(value)
    if csv_data is not None or replace_dataset:
        if isinstance(csv_data, str):
            csv_data = csv_data.encode("utf-8")
        fields.append("csv_data=?")
        values.append(sqlite3.Binary(csv_data) if csv_data is not None else None)
    fields.append("updated_at=datetime('now')")
    values.extend([existing["id"], session_id])
    with _connect(database_path) as conn:
        try:
            conn.execute(
                f"UPDATE workspaces SET {','.join(fields)} WHERE id=? AND session_id=?",
                values,
            )
        except sqlite3.IntegrityError as error:
            raise ValueError("A workspace with that name already exists.") from error


def rename_workspace(
    session_id: str | int | None = None,
    identifier: int | str | None = None,
    new_name: str | None = None,
    database_path: str | Path = DB_PATH,
    **legacy: Any,
) -> None:
    if session_id is None:
        session_id = legacy.pop("workspace_id", None)
    if identifier is None:
        identifier = legacy.pop("name", None)
    if legacy:
        raise TypeError(f"Unexpected arguments: {', '.join(legacy)}")
    if session_id is None or identifier is None:
        raise TypeError("A session/workspace identifier and new name are required.")
    if isinstance(session_id, int):
        owner, workspace_id, clean_name = LEGACY_SESSION_ID, session_id, str(identifier).strip()
        if new_name and ("/" in new_name or "\\" in new_name):
            database_path = new_name
    else:
        owner = session_id
        if not isinstance(identifier, int) or new_name is None:
            raise TypeError("Use rename_workspace(session_id, workspace_id, new_name).")
        workspace_id, clean_name = identifier, new_name.strip()
    if not clean_name:
        raise ValueError("Enter a workspace name.")
    if clean_name.casefold() == DEFAULT_WORKSPACE_NAME.casefold():
        raise ValueError(f"{DEFAULT_WORKSPACE_NAME} is reserved.")
    update_workspace(
        workspace_id, name=clean_name, session_id=owner, database_path=database_path
    )


def delete_workspace(
    identifier: int | str,
    database_path: str | Path = DB_PATH,
    session_id: str = LEGACY_SESSION_ID,
) -> None:
    row = get_workspace(identifier, database_path, session_id)
    if row is None:
        raise ValueError("The selected workspace does not exist in this session.")
    if row["name"].casefold() == DEFAULT_WORKSPACE_NAME.casefold():
        raise ValueError("The default sample workspace cannot be deleted.")
    with _connect(database_path) as conn:
        conn.execute(
            "DELETE FROM workspaces WHERE id=? AND session_id=?",
            (row["id"], session_id),
        )
        conn.execute(
            "DELETE FROM preferences WHERE session_id=? AND key='active_workspace_id' AND value=?",
            (session_id, str(row["id"])),
        )


def set_preference(
    key: str, value: str, session_id: str = LEGACY_SESSION_ID,
    database_path: str | Path = DB_PATH,
) -> None:
    initialize_database(database_path, session_id)
    with _connect(database_path) as conn:
        conn.execute(
            """
            INSERT INTO preferences(session_id,key,value) VALUES(?,?,?)
            ON CONFLICT(session_id,key) DO UPDATE SET
                value=excluded.value,updated_at=datetime('now')
            """,
            (session_id, key, str(value)),
        )


def get_preference(
    key: str, default: str = "", session_id: str = LEGACY_SESSION_ID,
    database_path: str | Path = DB_PATH,
) -> str:
    initialize_database(database_path, session_id)
    with _connect(database_path) as conn:
        row = conn.execute(
            "SELECT value FROM preferences WHERE session_id=? AND key=?",
            (session_id, key),
        ).fetchone()
    return str(row["value"]) if row else default


def export_workspace(
    identifier: int | str, database_path: str | Path = DB_PATH,
    session_id: str = LEGACY_SESSION_ID,
) -> bytes:
    row = get_workspace(identifier, database_path, session_id)
    if row is None:
        raise ValueError("The selected workspace does not exist in this session.")
    data = row["csv_data"]
    if data is None and row["source_file"] == "generated":
        sample = Path(__file__).with_name("social_media_marketing_data.csv")
        data = sample.read_bytes() if sample.exists() else None
    payload = {
        "format": "universal-analytics-workspace",
        "version": 1,
        "workspace": {
            "name": row["name"],
            "source_file": row["source_file"],
            "currency": row["currency"],
            "filters": row["filters"],
            "mapping": _json_dict(row["mapping_json"]),
            "dataset_base64": base64.b64encode(data).decode("ascii") if data else None,
        },
    }
    return json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")


def import_workspace(
    raw_json: bytes | str | dict[str, Any],
    session_id: str = LEGACY_SESSION_ID,
    database_path: str | Path = DB_PATH,
) -> int:
    if isinstance(raw_json, bytes):
        raw_json = raw_json.decode("utf-8")
    payload = json.loads(raw_json) if isinstance(raw_json, str) else raw_json
    if "workspace" in payload:
        payload = payload["workspace"]
    data = payload.get("dataset_base64", payload.get("csv_data_b64"))
    csv_data = base64.b64decode(data, validate=True) if data else payload.get("csv_data")
    return create_workspace(
        session_id=session_id,
        name=str(payload.get("name") or "Imported Study"),
        csv_data=csv_data,
        currency=str(payload.get("currency") or "USD ($)"),
        filters=payload.get("filters") if isinstance(payload.get("filters"), dict) else {},
        source_file=str(payload.get("source_file") or payload.get("source_name") or "imported.csv"),
        mapping=payload.get("mapping") if isinstance(payload.get("mapping"), dict) else {},
        database_path=database_path,
    )


def restore_workspace(
    backup: bytes, name_override: str | None = None,
    database_path: str | Path = DB_PATH,
    session_id: str = LEGACY_SESSION_ID,
) -> int:
    if name_override:
        payload = json.loads(backup.decode("utf-8"))
        payload.setdefault("workspace", payload)
        payload["workspace"]["name"] = name_override
        backup = json.dumps(payload).encode("utf-8")
    return import_workspace(backup, session_id, database_path)
