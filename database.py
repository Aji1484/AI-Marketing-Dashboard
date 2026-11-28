import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "workbench.sqlite3"
DEFAULT_CSV_PATH = BASE_DIR / "social_media_marketing_data.csv"
DEFAULT_WORKSPACE_NAME = "Default Sample Study"


class SafeWorkspaceDict(dict):
    def __getitem__(self, key: str) -> Any:
        if key in self:
            return super().__getitem__(key)
        if key in ("source_file", "file_name", "source_name", "filename"):
            return "social_media_marketing_data.csv"
        if key in ("csv_data", "data", "raw_bytes"):
            return b""
        if key == "filters":
            return {}
        return ""


def _get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _read_default_csv_bytes() -> bytes:
    if DEFAULT_CSV_PATH.exists():
        return DEFAULT_CSV_PATH.read_bytes()
    return b""


def _to_bytes(val: Any) -> bytes:
    if isinstance(val, bytes):
        return val
    if isinstance(val, memoryview):
        return bytes(val)
    if isinstance(val, str):
        return val.encode("utf-8", errors="ignore")
    return b""


def init_db() -> None:
    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
    with _get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS workspaces (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT UNIQUE NOT NULL,
                csv_data BLOB NOT NULL,
                source_file TEXT DEFAULT 'social_media_marketing_data.csv',
                currency TEXT DEFAULT 'USD ($)',
                filters_json TEXT DEFAULT '{}',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        cols = [
            row["name"]
            for row in conn.execute("PRAGMA table_info(workspaces)").fetchall()
        ]
        if "created_at" not in cols:
            conn.execute("ALTER TABLE workspaces ADD COLUMN created_at TEXT DEFAULT ''")
            conn.execute("UPDATE workspaces SET created_at = updated_at WHERE created_at = '' OR created_at IS NULL")
        if "source_file" not in cols:
            conn.execute("ALTER TABLE workspaces ADD COLUMN source_file TEXT DEFAULT 'social_media_marketing_data.csv'")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS preferences (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """
        )
        row = conn.execute(
            "SELECT id FROM workspaces WHERE name = ?", (DEFAULT_WORKSPACE_NAME,)
        ).fetchone()
        if not row:
            conn.execute(
                """
                INSERT INTO workspaces (name, csv_data, source_file, currency, filters_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    DEFAULT_WORKSPACE_NAME,
                    _read_default_csv_bytes(),
                    "social_media_marketing_data.csv",
                    "USD ($)",
                    "{}",
                    now,
                    now,
                ),
            )
        conn.commit()


def initialize_database() -> None:
    init_db()


def list_workspaces() -> List[Dict[str, Any]]:
    init_db()
    with _get_conn() as conn:
        rows = conn.execute(
            "SELECT id, name, source_file, currency, created_at, updated_at FROM workspaces ORDER BY id ASC"
        ).fetchall()
    result = []
    for r in rows:
        item = SafeWorkspaceDict(dict(r))
        if not item.get("created_at"):
            item["created_at"] = item.get("updated_at", "")
        src = item.get("source_file") or "social_media_marketing_data.csv"
        item["source_file"] = src
        item["file_name"] = src
        item["source_name"] = src
        result.append(item)
    return result


def get_workspaces() -> List[Dict[str, Any]]:
    return list_workspaces()


def save_workspace(
    name: str,
    csv_data: Union[bytes, str] = b"",
    currency: str = "USD ($)",
    filters: Optional[Dict[str, Any]] = None,
    source_file: str = "data.csv",
    file_name: Optional[str] = None,
    **kwargs: Any,
) -> int:
    init_db()
    if not csv_data and "df_csv" in kwargs:
        csv_data = kwargs["df_csv"]
    raw_bytes = _to_bytes(csv_data)
    src = file_name or source_file or kwargs.get("source_name") or "data.csv"
    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
    filters_str = json.dumps(filters or {})
    clean_name = name.strip() or DEFAULT_WORKSPACE_NAME
    with _get_conn() as conn:
        conn.execute(
            """
            INSERT INTO workspaces (name, csv_data, source_file, currency, filters_json, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(name) DO UPDATE SET
                csv_data = excluded.csv_data,
                source_file = excluded.source_file,
                currency = excluded.currency,
                filters_json = excluded.filters_json,
                updated_at = excluded.updated_at
            """,
            (clean_name, raw_bytes, src, currency, filters_str, now, now),
        )
        conn.commit()
        row = conn.execute(
            "SELECT id FROM workspaces WHERE name = ?", (clean_name,)
        ).fetchone()
    return int(row["id"]) if row else 1


def update_workspace(
    identifier: Union[int, str],
    name: Optional[str] = None,
    csv_data: Union[bytes, str, None] = None,
    currency: Optional[str] = None,
    filters: Optional[Dict[str, Any]] = None,
    source_file: Optional[str] = None,
    file_name: Optional[str] = None,
    **kwargs: Any,
) -> None:
    existing = load_workspace(identifier)
    target_name = (name or existing.get("name") or DEFAULT_WORKSPACE_NAME).strip()
    target_bytes = _to_bytes(csv_data) if csv_data is not None else _to_bytes(existing.get("csv_data", b""))
    target_src = file_name or source_file or kwargs.get("source_name") or existing.get("source_file") or "data.csv"
    target_currency = currency if currency is not None else existing.get("currency", "USD ($)")
    target_filters = filters if filters is not None else existing.get("filters", {})
    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
    with _get_conn() as conn:
        if name and existing.get("id") and target_name != existing.get("name"):
            conn.execute(
                """
                UPDATE workspaces
                SET name = ?, csv_data = ?, source_file = ?, currency = ?, filters_json = ?, updated_at = ?
                WHERE id = ?
                """,
                (target_name, target_bytes, target_src, target_currency, json.dumps(target_filters), now, existing["id"]),
            )
            conn.commit()
            return
    save_workspace(
        name=target_name,
        csv_data=target_bytes,
        currency=target_currency,
        filters=target_filters,
        source_file=target_src,
        **kwargs,
    )


def load_workspace(identifier: Union[int, str, None] = None) -> SafeWorkspaceDict:
    init_db()
    with _get_conn() as conn:
        row = None
        if isinstance(identifier, int):
            row = conn.execute(
                "SELECT * FROM workspaces WHERE id = ?", (identifier,)
            ).fetchone()
        elif isinstance(identifier, str) and identifier.strip():
            row = conn.execute(
                "SELECT * FROM workspaces WHERE name = ?", (identifier.strip(),)
            ).fetchone()
            if not row and identifier.isdigit():
                row = conn.execute(
                    "SELECT * FROM workspaces WHERE id = ?", (int(identifier),)
                ).fetchone()
        if not row:
            row = conn.execute(
                "SELECT * FROM workspaces WHERE name = ?", (DEFAULT_WORKSPACE_NAME,)
            ).fetchone()
    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
    data = SafeWorkspaceDict(dict(row)) if row else SafeWorkspaceDict({
        "id": 1,
        "name": DEFAULT_WORKSPACE_NAME,
        "csv_data": _read_default_csv_bytes(),
        "source_file": "social_media_marketing_data.csv",
        "currency": "USD ($)",
        "filters_json": "{}",
        "created_at": now,
        "updated_at": now,
    })
    data["csv_data"] = _to_bytes(data.get("csv_data", b""))
    if not data["csv_data"] and data.get("name") == DEFAULT_WORKSPACE_NAME:
        data["csv_data"] = _read_default_csv_bytes()
    src = data.get("source_file") or "social_media_marketing_data.csv"
    data["source_file"] = src
    data["file_name"] = src
    data["source_name"] = src
    if not data.get("created_at"):
        data["created_at"] = data.get("updated_at") or now
    if not data.get("updated_at"):
        data["updated_at"] = data["created_at"]
    try:
        data["filters"] = json.loads(data.get("filters_json") or "{}")
    except json.JSONDecodeError:
        data["filters"] = {}
    return data


def get_workspace(identifier: Union[int, str, None] = None) -> SafeWorkspaceDict:
    return load_workspace(identifier)


def delete_workspace(identifier: Union[int, str]) -> None:
    init_db()
    with _get_conn() as conn:
        if isinstance(identifier, int) or (isinstance(identifier, str) and identifier.isdigit()):
            conn.execute(
                "DELETE FROM workspaces WHERE id = ? AND name != ?",
                (int(identifier), DEFAULT_WORKSPACE_NAME),
            )
        else:
            conn.execute(
                "DELETE FROM workspaces WHERE name = ? AND name != ?",
                (str(identifier), DEFAULT_WORKSPACE_NAME),
            )
        conn.commit()


def set_preference(key: str, value: str) -> None:
    init_db()
    with _get_conn() as conn:
        conn.execute(
