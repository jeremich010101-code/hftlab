"""Background job worker: a separate OS process (spawned by the server, or run standalone with
`python -m hftlab.worker`). It claims queued jobs from SQLite one at a time and runs them in a CHILD
process, so a hard kill on cancellation cannot corrupt the worker. Logs stream to
lab/logs/<job_id>.log (and the shared lab/logs/app.log), which the UI tails.

Cancellation: the job polls `cancel_requested` cooperatively (between days / boosting rounds / batches).
If it has not exited 30 s after the request, the child is terminated. A cancelled or failed job
never marks its experiment `completed`; partial artifacts remain on disk and are labelled.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
import traceback

from . import config as C
from . import store

HARD_KILL_AFTER_S = 30


class JobLog:
    def __init__(self, job_id: str):
        C.ensure_dirs()
        self.f = open(C.LOG_DIR / f"{job_id}.log", "a", encoding="utf-8", buffering=1, newline="\n")
        self.app = open(C.LOG_DIR / "app.log", "a", encoding="utf-8", buffering=1, newline="\n")
        self.job_id = job_id

    def __call__(self, msg: str, level: str = "INFO"):
        ts = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
        if level == "INFO" and ("WARNING" in msg or "warning" in msg[:30]):
            level = "WARN"
        for line in str(msg).splitlines() or [""]:
            s = f"{ts}Z {level:5s} [{self.job_id}] {line}\n"
            self.f.write(s)
            self.app.write(s)


def _resources() -> str:
    try:
        import psutil
        p = psutil.Process()
        s = f"rss={p.memory_info().rss / 2**30:.2f}GB cpu={psutil.cpu_percent(None):.0f}% ram_used={psutil.virtual_memory().percent:.0f}%"
        try:
            import torch
            if torch.cuda.is_available() and torch.cuda.is_initialized():
                s += f" gpu_mem={torch.cuda.memory_allocated() / 2**20:.0f}MB"
        except Exception:
            pass
        return s
    except Exception:
        return ""


def run_job(job: dict):
    """Executed inside the child process."""
    log = JobLog(job["id"])
    jid = job["id"]
    last_res = [0.0]

    def progress(frac, msg):
        store.update_job(jid, progress=float(frac), progress_msg=str(msg))
        if time.time() - last_res[0] > 20:
            last_res[0] = time.time()
            log(f"[resources] {_resources()}")

    def should_cancel():
        return store.cancel_requested(jid)

    try:
        cfg = json.loads(job["config"])
        log(f"[worker] start {job['kind']} job (pid {os.getpid()})")
        log(f"[resources] {_resources()}")
        if job["kind"] == "prepare":
            from .dataset import prepare
            from .config import DatasetConfig
            man = prepare(DatasetConfig(**cfg), log=log, progress=progress, should_cancel=should_cancel)
            result = {"dataset_id": man["dataset_id"], "rows_total": man["rows_total"]}
        elif job["kind"] == "experiment":
            from .config import ExperimentConfig
            from .experiment import run_experiment
            r = run_experiment(ExperimentConfig(**cfg), jid, log=log, progress=progress, should_cancel=should_cancel,
                               resume=bool(job.get("resume")))
            result = {"experiment_id": r["experiment_id"]}
        else:
            raise ValueError(f"unknown job kind {job['kind']}")
        if store.cancel_requested(jid):
            raise KeyboardInterrupt("cancelled")
        store.update_job(jid, status="completed", finished=time.time(), progress=1.0, progress_msg="done", result=json.dumps(result))
        log("[worker] job completed")
    except BaseException as e:  # noqa: BLE001 - we must record every failure mode
        cancelled = isinstance(e, KeyboardInterrupt) or type(e).__name__ == "Cancelled" or store.cancel_requested(jid)
        if cancelled:
            log("[worker] job cancelled; partial artifacts (if any) are NOT marked successful", "WARN")
            store.update_job(jid, status="canceled", finished=time.time(), error="canceled by user")
            _mark_exp(jid, "canceled")
        else:
            tb = traceback.format_exc()
            log(f"[worker] job FAILED: {type(e).__name__}: {e}", "ERROR")
            log(tb, "ERROR")
            store.update_job(jid, status="failed", finished=time.time(), error=f"{type(e).__name__}: {e}\n{tb[-4000:]}")
            _mark_exp(jid, "failed")


def _mark_exp(jid, status):
    eid = jid.replace("job_", "exp_")
    e = store.get_experiment(eid)
    if e and e["status"] != "completed":
        e["status"] = status
        e["finished"] = time.time()
        store.upsert_experiment(e)


def loop(poll_s: float = 1.0):
    store.init()
    # jobs left 'running' by a crashed previous worker are failed honestly
    for j in store.list_jobs(1000):
        if j["status"] == "running":
            store.update_job(j["id"], status="failed", finished=time.time(), error="worker restarted while job was running")
            _mark_exp(j["id"], "failed")
    ctx = mp.get_context("spawn")
    while True:
        job = store.claim_next()
        if not job:
            time.sleep(poll_s)
            continue
        p = ctx.Process(target=run_job, args=(job,), daemon=False)
        p.start()
        store.update_job(job["id"], pid=p.pid)
        t_cancel = None
        while p.is_alive():
            p.join(1.0)
            if store.cancel_requested(job["id"]):
                t_cancel = t_cancel or time.time()
                if time.time() - t_cancel > HARD_KILL_AFTER_S:
                    p.terminate()
                    p.join(10)
                    JobLog(job["id"])("[worker] job did not stop cooperatively; process terminated", "WARN")
        j = store.get_job(job["id"])
        if j["status"] == "running":   # child died without recording (crash / terminate)
            st = "canceled" if j["cancel_requested"] else "failed"
            store.update_job(job["id"], status=st, finished=time.time(), error=j["error"] or f"worker process exited with code {p.exitcode}")
            _mark_exp(job["id"], st)
            JobLog(job["id"])(f"[worker] process exited with code {p.exitcode}; job marked {st}", "ERROR" if st == "failed" else "WARN")


if __name__ == "__main__":
    loop()
