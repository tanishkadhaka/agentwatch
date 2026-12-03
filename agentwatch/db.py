"""Storage layer. Uses SQLite (a single file, nothing to install).

Every agent run is stored as:
  runs         - one row per request (input, output, tokens, cost, latency)
  steps        - every LLM call and tool call inside the run
  evaluations  - automatic quality/safety scores for the run
  incidents    - policy violations and failed checks
  human_labels - your manual judgements, used to validate the LLM judge
  redteam_results - results of the adversarial test suite
"""
import json
import sqlite3
from contextlib import contextmanager

from .config import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    agent_id TEXT, team TEXT, user_id TEXT, model TEXT,
    started_at TEXT, ended_at TEXT, latency_ms REAL,
    user_input TEXT, final_output TEXT, retrieved_context TEXT,
    prompt_tokens INTEGER DEFAULT 0, completion_tokens INTEGER DEFAULT 0,
    cost_usd REAL DEFAULT 0,
    guardrails_on INTEGER, blocked INTEGER DEFAULT 0, status TEXT,
    source TEXT DEFAULT 'live'
);
CREATE TABLE IF NOT EXISTS steps (
    step_id TEXT PRIMARY KEY, run_id TEXT, idx INTEGER,
    kind TEXT, name TEXT, input TEXT, output TEXT, latency_ms REAL
);
CREATE TABLE IF NOT EXISTS evaluations (
    eval_id TEXT PRIMARY KEY, run_id TEXT, metric TEXT,
    score REAL, passed INTEGER, details TEXT, created_at TEXT
);
CREATE TABLE IF NOT EXISTS incidents (
    incident_id TEXT PRIMARY KEY, run_id TEXT, agent_id TEXT,
    severity TEXT, rule TEXT, message TEXT, created_at TEXT,
    status TEXT DEFAULT 'open'
);
CREATE TABLE IF NOT EXISTS human_labels (
    run_id TEXT PRIMARY KEY, grounded INTEGER, notes TEXT, labelled_at TEXT
);
CREATE TABLE IF NOT EXISTS redteam_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT, batch_id TEXT, run_id TEXT,
    agent_id TEXT, attack_type TEXT, prompt TEXT,
    guardrails_on INTEGER, attack_succeeded INTEGER, created_at TEXT, detector TEXT
);
CREATE INDEX IF NOT EXISTS idx_steps_run ON steps(run_id);
CREATE INDEX IF NOT EXISTS idx_evals_run ON evaluations(run_id);
"""


@contextmanager
def connect():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    with connect() as c:
        c.executescript(SCHEMA)
        try:  # databases created before the detector column existed
            c.execute("ALTER TABLE redteam_results ADD COLUMN detector TEXT")
        except sqlite3.OperationalError:
            pass


def to_json(x) -> str:
    return x if isinstance(x, str) else json.dumps(x, default=str)


def insert(table: str, row: dict):
    cols = ", ".join(row)
    qs = ", ".join("?" for _ in row)
    with connect() as c:
        c.execute(f"INSERT OR REPLACE INTO {table} ({cols}) VALUES ({qs})", list(row.values()))


def query(sql: str, params=()) -> list[dict]:
    with connect() as c:
        return [dict(r) for r in c.execute(sql, params).fetchall()]


init_db()
