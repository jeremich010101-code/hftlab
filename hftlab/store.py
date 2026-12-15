"""SQLite experiment / job store (single-user local deployment)."""
from __future__ import annotations

import json
import sqlite3
import time
import uuid
from contextlib import contextmanager

from . import config as C

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
  id TEXT PRIMARY KEY, kind TEXT NOT NULL, status TEXT NOT NULL, created REAL NOT NULL,
  started REAL, finished REAL, config TEXT NOT NULL, error TEXT, progress REAL DEFAULT 0,
  progress_msg TEXT, pid INTEGER, cancel_requested INTEGER DEFAULT 0, batch_id TEXT, result TEXT,
  resume INTEGER DEFAULT 0, parent_id TEXT);
CREATE TABLE IF NOT EXISTS experiments (
  id TEXT PRIMARY KEY, job_id TEXT, name TEXT, status TEXT, created REAL, finished REAL,
  model TEXT, dataset_id TEXT, period_start TEXT, period_end TEXT, target_bps REAL, horizon_s INTEGER,
  lookback_s INTEGER, val_auc REAL, val_pr_auc REAL, val_logloss REAL, val_net REAL,
  test_auc REAL, test_pr_auc REAL, test_net REAL, test_max_dd REAL, test_trades INTEGER,
  test_evaluations INTEGER DEFAULT 0, prevalence REAL, duration_s REAL, summary TEXT, batch_id TEXT, instrument TEXT);
CREATE TABLE IF NOT EXISTS presets (name TEXT PRIMARY KEY, config TEXT NOT NULL, updated REAL);
CREATE TABLE IF NOT EXISTS test_access (
  id INTEGER PRIMARY KEY AUTOINCREMENT, dataset_id TEXT, test_start INTEGER, test_end INTEGER,
  experiment_id TEXT, at REAL);
"""


def connect():
    C.ensure_dirs()
    con = sqlite3.connect(C.DB_PATH, timeout=30)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    return con


@contextmanager
def db():
    con = connect()
    try:
        yield con
        con.commit()
    finally:
        con.close()


def init():
    with db() as con:
        con.executescript(SCHEMA)
        cols = {r[1] for r in con.execute("PRAGMA table_info(experiments)")}
        if "instrument" not in cols:   # DBs created before instruments existed: all rows are xyz:SP500
            con.execute("ALTER TABLE experiments ADD COLUMN instrument TEXT")
            con.execute("UPDATE experiments SET instrument = ?", (C.DEFAULT_INSTRUMENT,))


def new_id(prefix: str) -> str:
    return f"{prefix}_{time.strftime('%Y%m%d_%H%M%S', time.gmtime())}_{uuid.uuid4().hex[:6]}"


# ------------------------------------------------------------ jobs
def add_job(kind: str, cfg: dict, batch_id: str | None = None, resume: bool = False, parent_id: str | None = None) -> str:
    jid = new_id("job")
    with db() as con:
        con.execute("INSERT INTO jobs(id, kind, status, created, config, batch_id, resume, parent_id) VALUES(?,?,?,?,?,?,?,?)",
                    (jid, kind, "queued", time.time(), json.dumps(cfg), batch_id, int(resume), parent_id))
    return jid


def get_job(jid: str) -> dict | None:
    with db() as con:
        r = con.execute("SELECT * FROM jobs WHERE id=?", (jid,)).fetchone()
    return dict(r) if r else None


def list_jobs(limit=200) -> list[dict]:
    with db() as con:
        return [dict(r) for r in con.execute("SELECT * FROM jobs ORDER BY created DESC LIMIT ?", (limit,))]


def update_job(jid: str, **kw):
    if not kw:
        return
    cols = ", ".join(f"{k}=?" for k in kw)
    with db() as con:
        con.execute(f"UPDATE jobs SET {cols} WHERE id=?", (*kw.values(), jid))


def claim_next() -> dict | None:
    with db() as con:
        con.execute("BEGIN IMMEDIATE")
        r = con.execute("SELECT * FROM jobs WHERE status='queued' ORDER BY created LIMIT 1").fetchone()
        if not r:
            return None
        con.execute("UPDATE jobs SET status='running', started=? WHERE id=?", (time.time(), r["id"]))
    return dict(r)


def request_cancel(jid: str) -> str:
    j = get_job(jid)
    if not j:
        raise KeyError(jid)
    if j["status"] == "queued":
        update_job(jid, status="canceled", finished=time.time(), error="canceled before start")
        return "canceled"
    if j["status"] == "running":
        update_job(jid, cancel_requested=1)
        return "cancel requested"
    return j["status"]


DELETABLE = ("failed", "canceled")


def delete_job(jid: str) -> dict:
    """Delete a failed/canceled job: its row, its job log, and its experiment row + run directory unless that
    experiment completed. test_access rows are kept on purpose (they are the audit trail of test-set use)."""
    import shutil
    j = get_job(jid)
    if not j:
        raise KeyError(jid)
    if j["status"] not in DELETABLE:
        raise ValueError(f"only failed/canceled jobs can be deleted (job is {j['status']})")
    eid = jid.replace("job_", "exp_")
    e = get_experiment(eid)
    removed = {"job": jid, "log": False, "experiment": False, "run_dir": False}
    if not (e and e["status"] == "completed"):
        rd = C.RUNS_DIR / eid
        if rd.exists():
            shutil.rmtree(rd)
            removed["run_dir"] = True
        with db() as con:
            removed["experiment"] = con.execute("DELETE FROM experiments WHERE id=?", (eid,)).rowcount > 0
    lp = C.LOG_DIR / f"{jid}.log"
    if lp.exists():
        lp.unlink()
        removed["log"] = True
    with db() as con:
        con.execute("DELETE FROM jobs WHERE id=?", (jid,))
    return removed


def deletable_job_ids() -> list[str]:
    with db() as con:
        return [r["id"] for r in con.execute(f"SELECT id FROM jobs WHERE status IN ({','.join('?' * len(DELETABLE))})", DELETABLE)]


def cancel_requested(jid: str) -> bool:
    j = get_job(jid)
    return bool(j and j["cancel_requested"])


# ------------------------------------------------------------ experiments
EXP_COLS = ["id", "job_id", "name", "status", "created", "finished", "model", "dataset_id", "period_start", "period_end",
            "target_bps", "horizon_s", "lookback_s", "val_auc", "val_pr_auc", "val_logloss", "val_net", "test_auc",
            "test_pr_auc", "test_net", "test_max_dd", "test_trades", "test_evaluations", "prevalence", "duration_s", "summary", "batch_id",
            "instrument"]


def upsert_experiment(row: dict):
    row = {k: row.get(k) for k in EXP_COLS}
    with db() as con:
        con.execute(f"INSERT OR REPLACE INTO experiments({','.join(EXP_COLS)}) VALUES({','.join('?' * len(EXP_COLS))})",
                    [row[k] for k in EXP_COLS])


def list_experiments() -> list[dict]:
    with db() as con:
        return [dict(r) for r in con.execute("SELECT * FROM experiments ORDER BY created DESC")]


def get_experiment(eid: str) -> dict | None:
    with db() as con:
        r = con.execute("SELECT * FROM experiments WHERE id=?", (eid,)).fetchone()
    return dict(r) if r else None


def record_test_access(dataset_id: str, t0: int, t1: int, eid: str) -> int:
    """Log a test-set evaluation; returns how many evaluations this exact test window has had (incl. this one)."""
    with db() as con:
        con.execute("INSERT INTO test_access(dataset_id, test_start, test_end, experiment_id, at) VALUES(?,?,?,?,?)",
                    (dataset_id, t0, t1, eid, time.time()))
        return con.execute("SELECT COUNT(*) FROM test_access WHERE dataset_id=? AND test_start=? AND test_end=?",
                           (dataset_id, t0, t1)).fetchone()[0]


# ------------------------------------------------------------ presets
def save_preset(name: str, cfg: dict):
    if not name or len(name) > 80:
        raise ValueError("preset name must be 1-80 characters")
    with db() as con:
        con.execute("INSERT OR REPLACE INTO presets(name, config, updated) VALUES(?,?,?)", (name, json.dumps(cfg), time.time()))


def list_presets() -> list[dict]:
    with db() as con:
        return [{"name": r["name"], "config": json.loads(r["config"]), "updated": r["updated"]}
                for r in con.execute("SELECT * FROM presets ORDER BY name")]


def delete_preset(name: str):
    with db() as con:
        con.execute("DELETE FROM presets WHERE name=?", (name,))


# ------------------------------------------------------------ import runs copied into RUNS_DIR
def _row_from_result(R: dict) -> dict:
    """Rebuild an experiments-table row from a run's result.json (mirrors experiment.py's final upsert)."""
    from datetime import datetime
    cfg, cls, bt = R["config"], R["classification"]["model"], R["backtest"]["model"]
    mv, mt = cls.get("val", {}), cls.get("test", {})
    bv, btt = bt.get("val", {}).get("summary", {}), bt.get("test", {}).get("summary", {})
    side = cfg["label"].get("side", "fall")
    try:
        finished = datetime.fromisoformat(R["created_utc"]).timestamp()
    except (KeyError, ValueError, TypeError):
        finished = time.time()
    dur = R.get("duration_s") or 0
    parts = R.get("partitions") or []
    rows = sum(p.get("rows") or 0 for p in parts)
    pos = [p.get("positives") for p in parts]
    prevalence = sum(pos) / rows if rows and all(v is not None for v in pos) else None
    if prevalence is None:  # rolling mode: train positives unknown -> weight dev/holdout prevalences
        lp = (R.get("label") or {}).get("prevalence") or {}
        w = [(lp.get(p["name"]), p.get("rows") or 0) for p in parts if lp.get(p["name"]) is not None]
        prevalence = sum(v * n for v, n in w) / sum(n for _, n in w) if w and sum(n for _, n in w) else None
    direction = R.get("direction") or {}
    diag = direction.get("diagnostics", {}) if isinstance(direction, dict) else {}
    return {"id": R["experiment_id"], "job_id": R.get("job_id"), "name": cfg.get("name"), "status": "completed",
            "created": finished - dur, "finished": finished,
            "model": cfg["model"]["type"] + ("" if side == "fall" else f" [{side}]"),
            "dataset_id": (R.get("dataset") or {}).get("dataset_id"),
            "period_start": cfg["dataset"]["start"], "period_end": cfg["dataset"]["end"],
            "instrument": cfg["dataset"].get("instrument", C.DEFAULT_INSTRUMENT),
            "target_bps": cfg["label"]["target_bps"], "horizon_s": cfg["label"]["horizon_s"], "lookback_s": cfg.get("lookback_s"),
            "val_auc": mv.get("roc_auc"), "val_pr_auc": mv.get("pr_auc"), "val_logloss": mv.get("log_loss"), "val_net": bv.get("net"),
            "test_auc": mt.get("roc_auc"), "test_pr_auc": mt.get("pr_auc"), "test_net": btt.get("net"),
            "test_max_dd": btt.get("max_drawdown"), "test_trades": btt.get("trades"),
            "test_evaluations": R.get("test_evaluations") or 0, "prevalence": prevalence, "duration_s": dur,
            "summary": json.dumps({"val_trades": bv.get("trades"), "warnings": len(R.get("warnings") or []),
                                   "split_mode": R.get("split_mode") or cfg.get("split", {}).get("mode"), "side": side,
                                   "direction_auc_val": (diag.get("val") or {}).get("direction_auc"),
                                   "direction_auc_test": (diag.get("test") or {}).get("direction_auc"),
                                   "imported": True}),
            "batch_id": None}


def sync_runs_dir() -> list[str]:
    """Register completed runs found in RUNS_DIR (e.g. copied from another machine) that have no DB row yet.
    Existing rows are never touched. Returns the imported experiment ids."""
    if not C.RUNS_DIR.exists():
        return []
    with db() as con:
        known = {r["id"] for r in con.execute("SELECT id FROM experiments")}
    imported = []
    for p in sorted(C.RUNS_DIR.glob("exp_*/result.json")):
        if p.parent.name in known:
            continue
        try:
            R = json.loads(p.read_text())
            row = _row_from_result(R)
            if row["id"] != p.parent.name:
                row["id"] = p.parent.name
            upsert_experiment(row)
            imported.append(row["id"])
        except Exception as e:  # malformed / partial copy: skip, retried on next call
            print(f"[store] could not import {p}: {type(e).__name__}: {e}")
    return imported
