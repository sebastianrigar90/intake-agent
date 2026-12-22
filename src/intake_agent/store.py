"""SQLite state: runs, audit events, actions (the approval queue) and tickets."""

import json
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs(
  id TEXT PRIMARY KEY, created TEXT, event_id TEXT UNIQUE, request TEXT, provider TEXT,
  status TEXT, answer TEXT DEFAULT '', tokens INTEGER DEFAULT 0, ms INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS events(
  id INTEGER PRIMARY KEY, ts TEXT, run_id TEXT, kind TEXT, data TEXT);
CREATE TABLE IF NOT EXISTS actions(
  id TEXT PRIMARY KEY, run_id TEXT, created TEXT, tool TEXT, args TEXT, reason TEXT,
  status TEXT, result TEXT DEFAULT '{}', decided_by TEXT DEFAULT '',
  UNIQUE(run_id, tool, args));
CREATE TABLE IF NOT EXISTS tickets(
  id INTEGER PRIMARY KEY, project_id TEXT, title TEXT, summary TEXT, kind TEXT,
  hours REAL, status TEXT DEFAULT 'open');
"""


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def new_id() -> str:
    return uuid.uuid4().hex[:12]


class Store:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        with self.db() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)

    @contextmanager
    def db(self) -> Iterator[sqlite3.Connection]:
        con = sqlite3.connect(self.path, timeout=10)
        con.row_factory = sqlite3.Row
        try:
            with con:
                yield con
        finally:
            con.close()

    def rows(self, sql: str, *params: Any) -> list[dict[str, Any]]:
        with self.db() as db:
            return [dict(r) for r in db.execute(sql, params)]

    def create_run(self, request: str, provider: str, event_id: str | None) -> tuple[str, bool]:
        """Returns (run_id, created). A repeated event_id returns the existing run."""
        run_id = new_id()
        with self.db() as db:
            cur = db.execute(
                "INSERT OR IGNORE INTO runs(id,created,event_id,request,provider,status)"
                " VALUES(?,?,?,?,?,'running')",
                (run_id, now(), event_id, request, provider),
            )
            if cur.rowcount:
                return run_id, True
            row = db.execute("SELECT id FROM runs WHERE event_id=?", (event_id,)).fetchone()
            return str(row["id"]), False

    def finish_run(self, run_id: str, status: str, answer: str, tokens: int, ms: int) -> None:
        with self.db() as db:
            db.execute(
                "UPDATE runs SET status=?,answer=?,tokens=?,ms=? WHERE id=?",
                (status, answer, tokens, ms, run_id),
            )

    def log(self, run_id: str, kind: str, **data: Any) -> None:
        with self.db() as db:
            db.execute(
                "INSERT INTO events(ts,run_id,kind,data) VALUES(?,?,?,?)",
                (now(), run_id, kind, json.dumps(data, ensure_ascii=False)),
            )

    def add_action(
        self, run_id: str, tool: str, args: dict[str, Any], status: str, reason: str
    ) -> tuple[dict[str, Any], bool]:
        """Same tool + same arguments in one run is the same action, never a second one."""
        payload = json.dumps(args, sort_keys=True, ensure_ascii=False)
        with self.db() as db:
            cur = db.execute(
                "INSERT OR IGNORE INTO actions(id,run_id,created,tool,args,reason,status)"
                " VALUES(?,?,?,?,?,?,?)",
                (new_id(), run_id, now(), tool, payload, reason, status),
            )
            row = db.execute(
                "SELECT * FROM actions WHERE run_id=? AND tool=? AND args=?",
                (run_id, tool, payload),
            ).fetchone()
            return dict(row), bool(cur.rowcount)

    def claim(self, action_id: str, old: str, new: str, by: str) -> dict[str, Any] | None:
        """Atomic status change: with two simultaneous approvals only one wins."""
        with self.db() as db:
            cur = db.execute(
                "UPDATE actions SET status=?,decided_by=? WHERE id=? AND status=?",
                (new, by, action_id, old),
            )
            if not cur.rowcount:
                return None
            return dict(db.execute("SELECT * FROM actions WHERE id=?", (action_id,)).fetchone())

    def finish_action(self, action_id: str, status: str, result: dict[str, Any]) -> None:
        with self.db() as db:
            db.execute(
                "UPDATE actions SET status=?,result=? WHERE id=?",
                (status, json.dumps(result, ensure_ascii=False), action_id),
            )

    def metrics(self) -> dict[str, Any]:
        def counts(table: str) -> dict[str, int]:
            sql = f"SELECT status, COUNT(*) n FROM {table} GROUP BY status"  # noqa: S608
            return {r["status"]: r["n"] for r in self.rows(sql)}

        agg = self.rows("SELECT COUNT(*) n, SUM(tokens) tokens, AVG(ms) ms FROM runs")[0]
        return {
            "runs": agg["n"],
            "runs_by_status": counts("runs"),
            "actions_by_status": counts("actions"),
            "total_tokens": agg["tokens"] or 0,
            "avg_ms": round(agg["ms"] or 0),
        }
