import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "workbench.sqlite3"
DEFAULT_CSV_PATH = BASE_DIR / "social_media_marketing_data.csv"
DEFAULT_WORKSPACE_NAME = "Default Sample Study"


def _get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _read_default_csv() -> str:
    if DEFAULT_CSV_PATH.exists():
        return DEFAULT_CSV_PATH.read_text(encoding="utf-8", errors="ignore")
    return ""


def init_db() -> None:
    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
    with _get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS workspaces (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT UNIQUE NOT NULL,
                csv_data TEXT NOT NULL,
                currency TEXT DEFAULT 'USD ($)',
                filters_json TEXT DEFAULT '{}',
                updated_at TEXT NOT NULL
            )
            """
        )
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
                INSERT INTO workspaces (name, csv_data, currency, filters_json, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (DEFAULT_WORKSPACE_NAME, _read_default_csv(), "USD ($)", "{}", now),
            )
        conn.commit()


def initialize_database() -> None:
    init_db()


def list_workspaces() -> List[Dict[str, Any]]:
    init_db()
    with _get_conn() as conn:
        rows = conn.execute(
            "SELECT id, name, currency, updated_at FROM workspaces ORDER BY id ASC"
        ).fetchall()
    return [dict(r) for r in rows]


def get_workspaces() -> List[Dict[str, Any]]:
    return list_workspaces()


def save_workspace(
    name: str,
    csv_data: str = "",
    currency: str = "USD ($)",
    filters: Optional[Dict[str, Any]] = None,
    **kwargs: Any,
) -> int:
    init_db()
    if not csv_data and "df_csv" in kwargs:
        csv_data = kwargs["df_csv"]
    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
    filters_str = json.dumps(filters or {})
    clean_name = name.strip() or DEFAULT_WORKSPACE_NAME
    with _get_conn() as conn:
        conn.execute(
            """
            INSERT INTO workspaces (name, csv_data, currency, filters_json, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(name) DO UPDATE SET
                csv_data = excluded.csv_data,
                currency = excluded.currency,
                filters_json = excluded.filters_json,
                updated_at = excluded.updated_at
            """,
            (clean_name, csv_data, currency, filters_str, now),
        )
        conn.commit()
        row = conn.execute(
            "SELECT id FROM workspaces WHERE name = ?", (clean_name,)
        ).fetchone()
    return int(row["id"]) if row else 1


def load_workspace(identifier: Union[int, str, None] = None) -> Dict[str, Any]:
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
    data = dict(row) if row else {
        "id": 1,
        "name": DEFAULT_WORKSPACE_NAME,
        "csv_data": _read_default_csv(),
        "currency": "USD ($)",
        "filters_json": "{}",
        "updated_at": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC"),
    }
    if not data.get("csv_data") and data.get("name") == DEFAULT_WORKSPACE_NAME:
        data["csv_data"] = _read_default_csv()
    try:
        data["filters"] = json.loads(data.get("filters_json") or "{}")
    except json.JSONDecodeError:
        data["filters"] = {}
    return data


def get_workspace(identifier: Union[int, str, None] = None) -> Dict[str, Any]:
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
            """
            INSERT INTO preferences (key, value) VALUES (?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            (key, str(value)),
        )
        conn.commit()


def get_preference(key: str, default: str = "") -> str:
    init_db()
    with _get_conn() as conn:
        row = conn.execute(
            "SELECT value FROM preferences WHERE key = ?", (key,)
        ).fetchone()
    return str(row["value"]) if row else default
