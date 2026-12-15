"""FastAPI server for the local dashboard. Training never runs in this process: jobs are queued in
SQLite and executed by the worker process (started automatically unless HFTLAB_NO_WORKER=1).

Run:  .venv/Scripts/python -m hftlab.server   (http://127.0.0.1:8765)
Binds to 127.0.0.1 only. No authentication: single-user local tool.
"""
from __future__ import annotations

import itertools
import json
import multiprocessing as mp
import os
import re
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel, ValidationError

from . import config as C
from . import dataset as D
from . import market as M
from . import store

app = FastAPI(title="hftlab")
STATIC = Path(__file__).parent / "static"
ID_RE = re.compile(r"^[A-Za-z0-9_]+$")
MAX_BATCH = 200


def _id(x: str) -> str:
    if not ID_RE.match(x or ""):
        raise HTTPException(400, "invalid id")
    return x


def _err(e: Exception):
    if isinstance(e, ValidationError):
        raise HTTPException(422, "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()))
    raise HTTPException(400, str(e))


@app.get("/", response_class=HTMLResponse)
def index():
    return HTMLResponse((STATIC / "index.html").read_text(encoding="utf-8"), headers={"Cache-Control": "no-store"})


@app.get("/api/options")
def options():
    from .models import HPARAMS
    return {"targets": C.TARGET_BPS_OPTIONS, "horizons": C.HORIZON_S_OPTIONS, "lookbacks": C.LOOKBACK_S_OPTIONS,
            "stop_mults": C.STOP_MULT_OPTIONS, "roll_train_presets": C.ROLL_TRAIN_PRESETS_S, "roll_test_presets": C.ROLL_TEST_PRESETS_S, "time_exit_presets": C.TIME_EXIT_PRESETS_S, "sample_steps": C.SAMPLE_STEP_OPTIONS_S,
            "models": C.MODEL_TYPES, "sequence_models": sorted(C.SEQUENCE_MODELS), "feature_groups": C.FEATURE_GROUPS,
            "hparams": HPARAMS,
            "instruments": {k: {"label": v["label"], "fee_bps": v["fee_bps"], "maker_fee_bps": v["maker_fee_bps"], "fee_note": v["fee_note"]} for k, v in C.INSTRUMENTS.items()},
            "defaults": {"experiment": json.loads(C.ExperimentConfig(dataset=C.DatasetConfig(start="2026-09-14", end="2026-09-21")).model_dump_json())},
            "resumable": {m: m in C.TORCH_MODELS for m in C.MODEL_TYPES},
            "orderflow_defaults": {k: C.orderflow_params(k) for k in C.INSTRUMENTS},
            "orderflow_fields": {k: v.description for k, v in C.OrderflowConfig.model_fields.items()}}


@app.get("/api/data/range")
def data_range(instrument: str = C.DEFAULT_INSTRUMENT):
    if instrument not in C.INSTRUMENTS:
        raise HTTPException(400, f"unknown instrument {instrument!r}")
    r = M.available_range(inst=instrument)
    r.pop("days", None)
    return r


class Prep(BaseModel):
    dataset: dict


@app.post("/api/dataset/status")
def dataset_status(p: Prep):
    try:
        cfg = C.DatasetConfig(**p.dataset)
    except Exception as e:
        _err(e)
    st = D.cache_status(cfg)
    if st["manifest"]:
        m = D.load_manifest(cfg.dataset_id())
        st["manifest_summary"] = {k: m.get(k) for k in ("rows_total", "rows_valid_now", "usable_by_horizon", "prevalence", "prevalence_rise", "quality_totals",
                                                    "warnings", "missing_days", "days", "prep_seconds", "per_day")}
    return st


@app.post("/api/dataset/prepare")
def dataset_prepare(p: Prep):
    try:
        cfg = C.DatasetConfig(**p.dataset)
    except Exception as e:
        _err(e)
    return {"job_id": store.add_job("prepare", cfg.model_dump())}


@app.get("/api/footprint", response_class=HTMLResponse)
def footprint(instrument: str = C.DEFAULT_INSTRUMENT, start: str = Query(...), end: str = Query(...),
              bar_s: int = Query(300, ge=10, le=86400), bin: float | None = Query(None, gt=0),
              ratio: float = Query(3.0, ge=1.1, le=20), div_bars: int = Query(6, ge=2, le=50), clock: str = "received"):
    """Self-contained footprint chart (hftlab.footprint) for [start, end); at most 120 bars."""
    from . import footprint as FP
    if instrument not in C.INSTRUMENTS:
        raise HTTPException(400, f"unknown instrument {instrument!r}")
    if clock not in ("received", "exchange"):
        raise HTTPException(400, "clock must be received or exchange")
    try:
        t0, t1 = FP._ms(start), FP._ms(end)
    except Exception:
        raise HTTPException(400, "invalid start/end")
    if t1 <= t0:
        raise HTTPException(400, "end must be after start")
    nbar = (t1 - t0) / (bar_s * 1000)
    if nbar > 120:
        raise HTTPException(400, f"too many bars ({nbar:.0f}); max 120: shorten the range or lengthen the bar")
    try:
        fp = FP.build(instrument, start, end, bar_s, bin, ratio, clock)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return HTMLResponse(FP.render(fp, div_bars), headers={"Cache-Control": "no-store"})


@app.get("/api/datasets")
def datasets():
    return D.list_datasets()


class Exp(BaseModel):
    config: dict
    resume_from: str | None = None


def _exp_cfg(d: dict) -> C.ExperimentConfig:
    from .models import validate_params
    cfg = C.ExperimentConfig(**d)
    validate_params(cfg.model.type, cfg.model.params)
    return cfg


@app.post("/api/experiment/preview")
def exp_preview(e: Exp):
    from .experiment import estimate
    try:
        cfg = _exp_cfg(e.config)
        return estimate(cfg) | {"time_exit_differs": (cfg.backtest.time_exit_s or cfg.label.horizon_s) != cfg.label.horizon_s}
    except Exception as ex:
        _err(ex)


@app.post("/api/experiment/run")
def exp_run(e: Exp):
    try:
        cfg = _exp_cfg(e.config)
    except Exception as ex:
        _err(ex)
    return {"job_id": store.add_job("experiment", cfg.model_dump())}


class Batch(BaseModel):
    config: dict
    grid: dict          # {"label.target_bps": [10, 15], "model.type": [...], "model.params.learning_rate": [...]}
    confirm: bool = False


def _set(d: dict, path: str, v):
    keys = path.split(".")
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = v


ALLOWED_GRID = re.compile(r"^(label\.(target_bps|horizon_s|side|kind)|combine\.(rule|top_quantile)|lookback_s|model\.(type|seed)|model\.params\.[a-z_]+|backtest\.(stop_mult|time_exit_s|top_quantile|threshold))$")


@app.post("/api/experiment/batch")
def exp_batch(b: Batch):
    from .experiment import estimate
    for k, vals in b.grid.items():
        if not ALLOWED_GRID.match(k) or not isinstance(vals, list) or not vals:
            raise HTTPException(400, f"grid key {k!r} not allowed or empty")
    keys = list(b.grid)
    combos = list(itertools.product(*[b.grid[k] for k in keys])) if keys else [()]
    cfgs, errors = [], []
    for c in combos:
        d = json.loads(json.dumps(b.config))
        for k, v in zip(keys, c):
            if k == "model.type":   # switching model resets hyperparameters to that model's defaults
                d.setdefault("model", {})["params"] = {}
            _set(d, k, v)
            if k == "backtest.stop_mult" and d.get("label", {}).get("kind", "bracket") == "bracket":
                _set(d, "label.stop_mult", v)   # bracket label: the label stop is the trading stop
        try:
            cfgs.append(_exp_cfg(d))
        except Exception as ex:
            errors.append({"combo": dict(zip(keys, c)), "error": str(ex)[:300]})
    est = [estimate(c) for c in cfgs[:3]] if cfgs else []
    warn = sorted({w for c in cfgs[:50] for w in estimate(c)["warnings"]}) if cfgs else []
    preview = {"combinations": len(combos), "valid": len(cfgs), "invalid": errors[:20], "max_batch": MAX_BATCH,
               "example_estimate": est[0] if est else None, "warnings": warn}
    if not b.confirm:
        return preview | {"queued": False}
    if len(cfgs) > MAX_BATCH:
        raise HTTPException(400, f"{len(cfgs)} combinations exceed the batch limit {MAX_BATCH}; narrow the grid")
    bid = store.new_id("batch")
    jobs = [store.add_job("experiment", c.model_dump() | {"name": c.name or f"{bid}"}, batch_id=bid) for c in cfgs]
    return preview | {"queued": True, "batch_id": bid, "job_ids": jobs}


@app.get("/api/jobs")
def jobs():
    out = []
    for j in store.list_jobs(300):
        cfg = json.loads(j["config"])
        j["summary"] = (f"{cfg.get('model', {}).get('type')} [{cfg.get('label', {}).get('side', 'fall')}] d={cfg.get('label', {}).get('target_bps')}bps H={cfg.get('label', {}).get('horizon_s')}s "
                        f"L={cfg.get('lookback_s')}s {cfg['dataset']['start'][:10]}..{cfg['dataset']['end'][:10]}") if j["kind"] == "experiment" \
            else f"prepare {cfg['start'][:16]}..{cfg['end'][:16]}"
        j["resumable"] = j["kind"] == "experiment" and cfg.get("model", {}).get("type") in C.TORCH_MODELS
        j.pop("config")
        out.append(j)
    return out


@app.post("/api/jobs/{jid}/cancel")
def job_cancel(jid: str):
    try:
        return {"status": store.request_cancel(_id(jid))}
    except KeyError:
        raise HTTPException(404, "job not found")


@app.delete("/api/jobs/{jid}")
def job_delete(jid: str):
    try:
        return store.delete_job(_id(jid))
    except KeyError:
        raise HTTPException(404, "job not found")
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/api/jobs/delete_failed")
def jobs_delete_failed():
    """Delete every failed/canceled job (and its non-completed experiment artifacts)."""
    ids = store.deletable_job_ids()
    for jid in ids:
        store.delete_job(jid)
    return {"deleted": len(ids)}


@app.post("/api/jobs/{jid}/rerun")
def job_rerun(jid: str, resume: bool = False):
    j = store.get_job(_id(jid))
    if not j:
        raise HTTPException(404, "job not found")
    cfg = json.loads(j["config"])
    if resume:
        if j["kind"] != "experiment" or cfg.get("model", {}).get("type") not in C.TORCH_MODELS:
            raise HTTPException(400, "resume is only supported for PyTorch models (epoch checkpoints); tree/sklearn models restart from scratch")
        if j["status"] not in ("failed", "canceled"):
            raise HTTPException(400, "only failed/canceled jobs can be resumed")
        ck = C.RUNS_DIR / jid.replace("job_", "exp_") / "checkpoint.pt"
        if not ck.exists():
            raise HTTPException(400, "no checkpoint was written (job stopped before the first epoch finished)")
        # resume continues training in the same run directory, under a new job id
        new = store.add_job(j["kind"], cfg, resume=True, parent_id=jid)
        src, dst = C.RUNS_DIR / jid.replace("job_", "exp_"), C.RUNS_DIR / new.replace("job_", "exp_")
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "checkpoint.pt").write_bytes(ck.read_bytes())
        return {"job_id": new, "resumed_from": jid}
    return {"job_id": store.add_job(j["kind"], cfg, parent_id=jid)}


@app.get("/api/jobs/{jid}/log", response_class=PlainTextResponse)
def job_log(jid: str, offset: int = 0):
    p = C.LOG_DIR / f"{_id(jid)}.log"
    if not p.exists():
        return ""
    with open(p, "rb") as f:
        f.seek(max(offset, 0))
        return f.read(2_000_000).decode("utf-8", "replace")


@app.get("/api/logs/tail")
def log_tail(offset: int = -1):
    """Shared app log. offset=-1 -> last 40 KB. Returns {offset, text}."""
    p = C.LOG_DIR / "app.log"
    if not p.exists():
        return {"offset": 0, "text": ""}
    size = p.stat().st_size
    if offset < 0 or offset > size:
        offset = max(0, size - 40_000)
    with open(p, "rb") as f:
        f.seek(offset)
        data = f.read(1_000_000)
    return {"offset": offset + len(data), "text": data.decode("utf-8", "replace")}


@app.get("/api/experiments")
def experiments():
    store.sync_runs_dir()  # pick up run folders copied into lab/runs (no DB row yet)
    return store.list_experiments()


def _result(eid: str) -> dict:
    p = C.RUNS_DIR / _id(eid) / "result.json"
    if not p.exists():
        raise HTTPException(404, "experiment has no result (not completed)")
    return json.loads(p.read_text())


@app.get("/api/experiments/{eid}")
def experiment_detail(eid: str):
    R = _result(eid)
    for role in R["classification"].values():
        for part in role.values():
            part.pop("by_week", None)
    return R


@app.post("/api/compare")
def compare(ids: list[str]):
    rows = []
    for eid in ids[:20]:
        R = _result(eid)
        row = {"id": eid, "model": R["config"]["model"]["type"], "target_bps": R["config"]["label"]["target_bps"],
               "horizon_s": R["config"]["label"]["horizon_s"], "lookback_s": R["config"]["lookback_s"],
               "period": f"{R['config']['dataset']['start'][:10]}..{R['config']['dataset']['end'][:10]}",
               "test_evaluations": R.get("test_evaluations")}
        for n in ("val", "test"):
            c = R["classification"]["model"][n]
            s = R["backtest"]["model"].get(n, {}).get("summary", {})
            row |= {f"{n}_prevalence": c.get("prevalence"), f"{n}_auc": c.get("roc_auc"), f"{n}_pr_auc": c.get("pr_auc"),
                    f"{n}_precision": c.get("precision"), f"{n}_logloss": c.get("log_loss"), f"{n}_trades": s.get("trades"),
                    f"{n}_net": s.get("net"), f"{n}_avg_bps": s.get("avg_ret_bps"), f"{n}_max_dd": s.get("max_drawdown")}
        row["equity_val"] = R["backtest"]["model"].get("val", {}).get("equity", {})
        row["equity_test"] = R["backtest"]["model"].get("test", {}).get("equity", {})
        rows.append(row)
    return rows


@app.post("/api/experiments/{eid}/report")
def drop_snapchart(eid: str):
    from .report import build_report
    _result(eid)
    p = build_report(_id(eid))
    return {"report": f"/api/experiments/{eid}/report.html", "path": p,
            "files": [f"/api/experiments/{eid}/files/{n}" for n in ("metrics.json", "config.json", "result.json")]}


class ReBacktest(BaseModel):
    variants: dict          # {name: {BacktestConfig overrides}}
    partitions: list[str] = ["val"]


@app.post("/api/experiments/{eid}/rebacktest")
def rebacktest_run(eid: str, r: ReBacktest):
    """Re-run the backtest of a finished experiment on its saved predictions (no retraining). Runs inside the request
    (FastAPI threadpool); it is a pure backtest, so it is much faster than training. Defaults to validation only:
    including 'test' is logged in test_access."""
    from .rebacktest import rebacktest_many
    _result(eid)
    if not r.variants or len(r.variants) > 20:
        raise HTTPException(400, "give 1-20 variants")
    parts = [p for p in r.partitions if p in ("val", "test")] or ["val"]
    try:
        res = rebacktest_many(_id(eid), r.variants, partitions=parts, log=lambda *_: None)
    except Exception as ex:
        _err(ex)
    t = res["table"].astype(object).where(res["table"].notna(), None)
    skipped = {n: {role: {part: d["skipped"] for part, d in parts_.items()} for role, parts_ in v["results"].items()}
               for n, v in res["variants"].items()}
    rows = t.to_dict("records")
    for row in rows:
        row["exit_reasons"] = res["variants"][row["variant"]]["results"][row["role"]][row["partition"]]["summary"].get("exit_reasons", {})
    return {"rebacktest_id": res["rebacktest_id"], "table": rows, "skipped": skipped,
            "warnings": res["warnings"], "dir": res.get("dir"), "duration_s": res["duration_s"]}


@app.get("/api/experiments/{eid}/report.html")
def report_html(eid: str, download: bool = False):
    p = C.RUNS_DIR / _id(eid) / "report" / "report.html"
    if not p.exists():
        raise HTTPException(404, "report not generated")
    return FileResponse(p, media_type="text/html", filename=f"{eid}_report.html" if download else None)


@app.get("/api/experiments/{eid}/files/{name}")
def report_file(eid: str, name: str):
    if name not in ("metrics.json", "config.json", "result.json") and not re.match(r"^trades_model_(val|test)\.csv$", name):
        raise HTTPException(400, "file not allowed")
    p = C.RUNS_DIR / _id(eid) / "report" / name
    if not p.exists():
        raise HTTPException(404, "not found")
    return FileResponse(p, filename=f"{eid}_{name}")


class Preset(BaseModel):
    name: str
    config: dict


@app.get("/api/presets")
def presets():
    return store.list_presets()


@app.post("/api/presets")
def preset_save(p: Preset):
    try:
        _exp_cfg(p.config)
        store.save_preset(p.name.strip(), p.config)
    except Exception as e:
        _err(e)
    return {"ok": True}


@app.delete("/api/presets/{name}")
def preset_delete(name: str):
    store.delete_preset(name)
    return {"ok": True}


@app.get("/api/system")
def system():
    import psutil
    out = {"cpu_count": psutil.cpu_count(), "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
           "ram_used_pct": psutil.virtual_memory().percent, "raw_dir": str(C.RAW_DIR), "work_dir": str(C.WORK_DIR)}
    try:
        import torch
        out["cuda"] = torch.cuda.is_available()
        out["gpu"] = torch.cuda.get_device_name(0) if out["cuda"] else None
    except Exception:
        out["cuda"] = False
    return out


def main():
    import uvicorn
    store.init()
    C.ensure_dirs()
    worker = None
    if os.environ.get("HFTLAB_NO_WORKER") != "1":
        import atexit
        import subprocess
        import sys
        wlog = open(C.LOG_DIR / "worker.out", "a")
        worker = subprocess.Popen([sys.executable, "-m", "hftlab.worker"], cwd=str(C.ROOT), stdout=wlog, stderr=subprocess.STDOUT)
        atexit.register(worker.terminate)
        print(f"worker process started (pid {worker.pid}); stdout/stderr -> {C.LOG_DIR / 'worker.out'}")
    port = int(os.environ.get("HFTLAB_PORT", "8765"))
    print(f"hftlab dashboard: http://127.0.0.1:{port}")
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    main()
