import base64, json, sqlite3
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "workbench.sqlite3"
DEFAULT_CSV_PATH = BASE_DIR / "social_media_marketing_data.csv"
DEFAULT_WORKSPACE_NAME = "Default Sample Study"


class SafeDict(dict):
    def __getitem__(self, k):
        if k in self:
            return super().__getitem__(k)
        if k in ("source_file", "file_name", "source_name", "filename"):
            return "social_media_marketing_data.csv"
        if k in ("csv_data", "data", "raw_bytes"):
            return _default_bytes()
        return {} if k == "filters" else ""


def _conn():
    c = sqlite3.connect(DB_PATH)
    c.row_factory = sqlite3.Row
    return c


def _default_bytes():
    return DEFAULT_CSV_PATH.read_bytes() if DEFAULT_CSV_PATH.exists() else b""


def _to_bytes(v):
    if isinstance(v, (bytes, memoryview)):
        return bytes(v)
    return v.encode("utf-8", errors="ignore") if isinstance(v, str) else b""


def init_db():
    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
    with _conn() as c:
        c.execute("CREATE TABLE IF NOT EXISTS workspaces (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT UNIQUE NOT NULL, csv_data BLOB, source_file TEXT, currency TEXT, filters_json TEXT, created_at TEXT, updated_at TEXT)")
        c.execute("CREATE TABLE IF NOT EXISTS preferences (key TEXT PRIMARY KEY, value TEXT)")
        cols = [r["name"] for r in c.execute("PRAGMA table_info(workspaces)").fetchall()]
        for col in ("source_file", "created_at"):
            if col not in cols:
                c.execute(f"ALTER TABLE workspaces ADD COLUMN {col} TEXT DEFAULT ''")
        if not c.execute("SELECT id FROM workspaces WHERE name = ?", (DEFAULT_WORKSPACE_NAME,)).fetchone():
            c.execute("INSERT INTO workspaces (name, csv_data, source_file, currency, filters_json, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)", (DEFAULT_WORKSPACE_NAME, _default_bytes(), "social_media_marketing_data.csv", "USD ($)", "{}", now, now))
        c.commit()


initialize_database = init_db


def list_workspaces():
    init_db()
    with _conn() as c:
        rows = c.execute("SELECT * FROM workspaces ORDER BY id ASC").fetchall()
    out = []
    for r in rows:
        d = SafeDict(dict(r))
        d["created_at"] = d.get("created_at") or d.get("updated_at") or ""
        d["source_file"] = d.get("source_file") or "social_media_marketing_data.csv"
        d["file_name"] = d["source_name"] = d["source_file"]
        out.append(d)
    return out


get_workspaces = list_workspaces


def save_workspace(name, csv_data=b"", currency="USD ($)", filters=None, source_file="data.csv", file_name=None, **kw):
    init_db()
    raw = _to_bytes(csv_data or kw.get("df_csv", b""))
    src = file_name or source_file or kw.get("source_name") or "data.csv"
    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
    clean = (name or DEFAULT_WORKSPACE_NAME).strip()
    with _conn() as c:
        c.execute("INSERT INTO workspaces (name, csv_data, source_file, currency, filters_json, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(name) DO UPDATE SET csv_data=excluded.csv_data, source_file=excluded.source_file, currency=excluded.currency, filters_json=excluded.filters_json, updated_at=excluded.updated_at", (clean, raw, src, currency, json.dumps(filters or {}), now, now))
        c.commit()
        row = c.execute("SELECT id FROM workspaces WHERE name = ?", (clean,)).fetchone()
    return int(row["id"]) if row else 1


def update_workspace(identifier, name=None, csv_data=None, currency=None, filters=None, source_file=None, file_name=None, **kw):
    ex = load_workspace(identifier)
    t_name = (name or ex.get("name") or DEFAULT_WORKSPACE_NAME).strip()
    t_bytes = _to_bytes(csv_data) if csv_data is not None else _to_bytes(ex.get("csv_data", b""))
    t_src = file_name or source_file or kw.get("source_name") or ex.get("source_file") or "data.csv"
    t_cur = currency if currency is not None else ex.get("currency", "USD ($)")
    t_flt = filters if filters is not None else ex.get("filters", {})
    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
    if name and ex.get("id") and t_name != ex.get("name"):
        with _conn() as c:
            c.execute("UPDATE workspaces SET name=?, csv_data=?, source_file=?, currency=?, filters_json=?, updated_at=? WHERE id=?", (t_name, t_bytes, t_src, t_cur, json.dumps(t_flt), now, ex["id"]))
            c.commit()
        return
    save_workspace(t_name, t_bytes, t_cur, t_flt, t_src, **kw)


def load_workspace(identifier=None):
    init_db()
    with _conn() as c:
        row = None
        if isinstance(identifier, int) or (isinstance(identifier, str) and identifier.isdigit()):
            row = c.execute("SELECT * FROM workspaces WHERE id = ?", (int(identifier),)).fetchone()
        elif isinstance(identifier, str) and identifier.strip():
            row = c.execute("SELECT * FROM workspaces WHERE name = ?", (identifier.strip(),)).fetchone()
        if not row:
            row = c.execute("SELECT * FROM workspaces WHERE name = ?", (DEFAULT_WORKSPACE_NAME,)).fetchone()
    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
    d = SafeDict(dict(row)) if row else SafeDict({"id": 1, "name": DEFAULT_WORKSPACE_NAME, "currency": "USD ($)", "created_at": now, "updated_at": now})
    d["csv_data"] = _to_bytes(d.get("csv_data", b"")) or _default_bytes()
    d["source_file"] = d.get("source_file") or "social_media_marketing_data.csv"
    d["file_name"] = d["source_name"] = d["source_file"]
    d["created_at"] = d.get("created_at") or d.get("updated_at") or now
    d["updated_at"] = d.get("updated_at") or d["created_at"]
    try:
        d["filters"] = json.loads(d.get("filters_json") or "{}")
    except Exception:
        d["filters"] = {}
    return d


get_workspace = load_workspace


def delete_workspace(identifier):
    init_db()
    with _conn() as c:
        if isinstance(identifier, int) or (isinstance(identifier, str) and identifier.isdigit()):
            c.execute("DELETE FROM workspaces WHERE id = ? AND name != ?", (int(identifier), DEFAULT_WORKSPACE_NAME))
        else:
            c.execute("DELETE FROM workspaces WHERE name = ? AND name != ?", (str(identifier), DEFAULT_WORKSPACE_NAME))
        c.commit()


def export_workspace(identifier=None):
    d = load_workspace(identifier)
    payload = {
        "name": d["name"],
        "source_file": d["source_file"],
        "currency": d["currency"],
        "filters": d["filters"],
        "created_at": d["created_at"],
        "updated_at": d["updated_at"],
        "csv_data_b64": base64.b64encode(_to_bytes(d["csv_data"])).decode("ascii"),
    }
    return json.dumps(payload, indent=2)


def import_workspace(raw_json):
    if isinstance(raw_json, (bytes, memoryview)):
        raw_json = bytes(raw_json).decode("utf-8", errors="ignore")
    payload = json.loads(raw_json) if isinstance(raw_json, str) else dict(raw_json)
    csv_bytes = base64.b64decode(payload["csv_data_b64"]) if payload.get("csv_data_b64") else _to_bytes(payload.get("csv_data", b""))
    return save_workspace(
        name=payload.get("name") or f"Imported Study {datetime.utcnow().strftime('%H%M%S')}",
        csv_data=csv_bytes,
        currency=payload.get("currency", "USD ($)"),
        filters=payload.get("filters", {}),
        source_file=payload.get("source_file", "imported.csv"),
    )


def set_preference(key, value):
    init_db()
    with _conn() as c:
        c.execute("INSERT INTO preferences (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, str(value)))
        c.commit()


def get_preference(key, default=""):
    init_db()
    with _conn() as c:
        row = c.execute("SELECT value FROM preferences WHERE key = ?", (key,)).fetchone()
    return str(row["value"]) if row else default
