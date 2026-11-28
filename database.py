import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

DB_PATH = Path(__file__).resolve().parent / "workbench.sqlite3"


def _get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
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
        conn.commit()


def initialize_database() -> None:
    init_db()


def list_workspaces() -> List[Dict[str, Any]]:
    init_db()
    with _get_conn() as conn:
        rows = conn.execute(
            "SELECT id, name, currency, updated_at FROM workspaces ORDER BY updated_at DESC"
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
) -> None:
    init_db()
    if not csv_data and "df_csv" in kwargs:
        csv_data = kwargs["df_csv"]
    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
    filters_str = json.dumps(filters or {})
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
            (name.strip(), csv_data, currency, filters_str, now),
        )
        conn.commit()


def load_workspace(name: str) -> Optional[Dict[str, Any]]:
    init_db()
    with _get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM workspaces WHERE name = ?", (name,)
        ).fetchone()
    if not row:
        return None
    data = dict(row)
    try:
        data["filters"] = json.loads(data.get("filters_json") or "{}")
    except json.JSONDecodeError:
        data["filters"] = {}
    return data


def get_workspace(name: str) -> Optional[Dict[str, Any]]:
    return load_workspace(name)


def delete_workspace(name: str) -> None:
    init_db()
    with _get_conn() as conn:
        conn.execute("DELETE FROM workspaces WHERE name = ?", (name,))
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
