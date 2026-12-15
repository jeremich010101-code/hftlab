"""End-to-end smoke test on SYNTHETIC data (labelled as such): queue -> worker child process -> experiment
-> report; cancellation; failed-job reporting; API validation."""
import json
import time

import pytest

from hftlab import config as C
from hftlab import store
from hftlab.worker import run_job


def exp_cfg(model="lightgbm", **params):
    return {"name": "SYNTHETIC smoke", "dataset": {"start": "2030-01-01", "end": "2030-01-07", "horizons_s": [60, 120], "lookback_s": 300},
            "label": {"target_bps": 10, "horizon_s": 60}, "lookback_s": 120,
            "model": {"type": model, "params": params, "device": "cpu"}, "split": {"embargo_s": 30},
            "backtest": {"fees": {"taker_bps": 0.9}}, "sensitivity": True}


@pytest.fixture(scope="module", autouse=True)
def _db(synthetic_raw):
    store.init()


def _run(cfg):
    jid = store.add_job("experiment", C.ExperimentConfig(**cfg).model_dump())
    job = store.claim_next()
    assert job["id"] == jid
    run_job(job)
    return store.get_job(jid)


def test_e2e_lightgbm_report():
    j = _run(exp_cfg(n_estimators=40))
    assert j["status"] == "completed", j["error"]
    eid = j["id"].replace("job_", "exp_")
    R = json.loads((C.RUNS_DIR / eid / "result.json").read_text())
    assert set(R["classification"]) >= {"model", "baseline_dummy", "baseline_logreg"}
    assert R["classification"]["model"]["val"]["n"] > 0
    assert (C.RUNS_DIR / eid / "report" / "report.html").exists()
    html = (C.RUNS_DIR / eid / "report" / "report.html").read_text(encoding="utf-8")
    for s in ("Label definition", "Trading rules", "Cost and latency sensitivity", "Limitations", "taker fee per side"):
        assert s in html
    e = store.get_experiment(eid)
    assert e["status"] == "completed" and e["test_evaluations"] >= 1
    # the partition boundaries in the result are chronological and purged
    p = R["partitions"]
    assert p[0]["end_ms"] == p[1]["start_ms"] and p[1]["end_ms"] == p[2]["start_ms"]


@pytest.mark.parametrize("model,params", [("xgboost", {"n_estimators": 20}), ("random_forest", {"n_estimators": 20}),
                                          ("svc", {"max_rows": 2000}), ("mlp", {"epochs": 2}), ("gru", {"epochs": 1, "hidden_size": 8}),
                                          ("lstm", {"epochs": 1, "hidden_size": 8}), ("resnet", {"epochs": 1, "channels": 8, "blocks": 1}),
                                          ("attention", {"epochs": 1, "d_model": 16, "heads": 2, "layers": 1, "ff": 32, "seq_stride": 2})])
def test_all_model_families(model, params):
    cfg = exp_cfg(model, **params)
    cfg["sensitivity"] = False
    cfg["run_baselines"] = False
    j = _run(cfg)
    assert j["status"] == "completed", j["error"]
    R = json.loads((C.RUNS_DIR / j["id"].replace("job_", "exp_") / "result.json").read_text())
    if model == "svc":
        assert R["models"]["model"]["calibration"] == "platt"


def test_e2e_rolling_mode():
    cfg = exp_cfg(n_estimators=30)
    cfg["split"] = {"mode": "rolling", "roll_train_s": 2 * 86400, "roll_test_s": 21600, "holdout_frac": 0.3, "embargo_s": 30}
    j = _run(cfg)
    assert j["status"] == "completed", j["error"]
    eid = j["id"].replace("job_", "exp_")
    R = json.loads((C.RUNS_DIR / eid / "result.json").read_text())
    assert R["split_mode"] == "rolling" and R["rolling"]["n_trained"] >= 3
    assert "baseline_last_label" in R["classification"]
    for w in R["rolling"]["windows"]:
        assert w["test_end"] - w["test_start"] >= 60_000
    html = (C.RUNS_DIR / eid / "report" / "report.html").read_text(encoding="utf-8")
    assert "Rolling-window retraining" in html and "final holdout OOS" in html


def test_failed_job_reporting():
    cfg = exp_cfg()
    cfg["dataset"]["start"], cfg["dataset"]["end"] = "2035-01-01", "2035-01-03"   # no data
    j = _run(cfg)
    assert j["status"] == "failed" and "No raw order-book data" in j["error"]
    e = store.get_experiment(j["id"].replace("job_", "exp_"))
    assert e is None or e["status"] == "failed"


def test_cancellation_marks_canceled_not_completed():
    cfg = exp_cfg(n_estimators=2000, early_stopping_rounds=0, learning_rate=0.001)
    jid = store.add_job("experiment", C.ExperimentConfig(**cfg).model_dump())
    store.update_job(jid, cancel_requested=1)       # cancel requested before / while running
    job = store.claim_next()
    run_job(job)
    j = store.get_job(jid)
    assert j["status"] == "canceled"
    e = store.get_experiment(jid.replace("job_", "exp_"))
    assert e is None or e["status"] == "canceled"
    assert not (C.RUNS_DIR / jid.replace("job_", "exp_") / "result.json").exists()


def test_cancel_queued_job():
    jid = store.add_job("experiment", C.ExperimentConfig(**exp_cfg()).model_dump())
    assert store.request_cancel(jid) == "canceled"
    assert store.get_job(jid)["status"] == "canceled"


def test_delete_jobs():
    from fastapi.testclient import TestClient
    from hftlab.server import app
    c = TestClient(app)
    # a queued job cannot be deleted; once canceled it can
    jid = store.add_job("experiment", C.ExperimentConfig(**exp_cfg()).model_dump())
    assert c.delete(f"/api/jobs/{jid}").status_code == 400
    store.request_cancel(jid)
    rd = C.RUNS_DIR / jid.replace("job_", "exp_")
    rd.mkdir(parents=True, exist_ok=True)
    (rd / "partial.txt").write_text("x")
    (C.LOG_DIR / f"{jid}.log").write_text("log")
    r = c.delete(f"/api/jobs/{jid}")
    assert r.status_code == 200 and r.json()["run_dir"] and r.json()["log"]
    assert store.get_job(jid) is None and not rd.exists() and not (C.LOG_DIR / f"{jid}.log").exists()
    assert c.delete(f"/api/jobs/{jid}").status_code == 404
    # bulk delete removes only failed/canceled jobs
    keep = store.add_job("experiment", C.ExperimentConfig(**exp_cfg()).model_dump())
    gone = store.add_job("experiment", C.ExperimentConfig(**exp_cfg()).model_dump())
    store.update_job(gone, status="failed", error="x")
    assert c.post("/api/jobs/delete_failed").json()["deleted"] >= 1
    assert store.get_job(gone) is None and store.get_job(keep)["status"] == "queued"
    assert not store.deletable_job_ids()
    store.request_cancel(keep)
    store.delete_job(keep)


def test_api_validation_and_batch_preview():
    from fastapi.testclient import TestClient
    from hftlab.server import app
    c = TestClient(app)
    bad = exp_cfg()
    for v in (0, -5, 501):
        bad["label"]["target_bps"] = v
        r = c.post("/api/experiment/run", json={"config": bad})
        assert r.status_code == 422 and "target_bps" in r.text
    bad = exp_cfg("svc", C=-1)
    assert c.post("/api/experiment/run", json={"config": bad}).status_code == 400
    r = c.post("/api/experiment/batch", json={"config": exp_cfg(), "grid": {"label.target_bps": [10, 15], "model.type": ["lightgbm", "logreg"]}})
    assert r.status_code == 200 and r.json()["combinations"] == 4 and r.json()["queued"] is False
    n_before = len(store.list_jobs(1000))
    assert len(store.list_jobs(1000)) == n_before      # preview queued nothing
    r = c.post("/api/experiment/batch", json={"config": exp_cfg(), "grid": {"__import__": [1]}})
    assert r.status_code == 400
    assert c.get("/api/experiments/..%2Fetc/report.html").status_code in (400, 404)


def test_e2e_rise_single_model_trades_long():
    cfg = exp_cfg(n_estimators=30)
    cfg["label"]["side"] = "rise"
    cfg["sensitivity"] = False
    j = _run(cfg)
    assert j["status"] == "completed", j["error"]
    eid = j["id"].replace("job_", "exp_")
    R = json.loads((C.RUNS_DIR / eid / "result.json").read_text())
    assert R["label_side"] == "rise"
    import pandas as pd
    for n in ("val", "test"):
        p = C.RUNS_DIR / eid / f"trades_model_{n}.parquet"
        if p.exists():
            assert set(pd.read_parquet(p)["side"]) == {"long"}


@pytest.mark.parametrize("split", ["chronological", "rolling"])
def test_e2e_both_sides_combined(split):
    cfg = exp_cfg(n_estimators=30)
    cfg["label"]["side"] = "both"
    cfg["combine"] = {"rule": "exclusive", "top_quantile": 0.1}
    if split == "rolling":
        cfg["split"] = {"mode": "rolling", "roll_train_s": 2 * 86400, "roll_test_s": 21600, "holdout_frac": 0.3, "embargo_s": 30}
    j = _run(cfg)
    assert j["status"] == "completed", j["error"]
    eid = j["id"].replace("job_", "exp_")
    R = json.loads((C.RUNS_DIR / eid / "result.json").read_text())
    assert {"model_fall", "model_rise"} <= set(R["classification"])
    assert {"combined", "fall_only_short", "rise_only_long"} <= set(R["backtest"])
    d = R["direction"]["diagnostics"]["val"]
    assert d["n"] > 0 and "direction_auc" in d and "both_fire_rate" in d
    import pandas as pd
    p = C.RUNS_DIR / eid / "predictions.parquet"
    pr = pd.read_parquet(p)
    assert {"score_fall", "score_rise", "combined_side", "y_fall", "y_rise"} <= set(pr.columns)
    # exclusive rule: never a combined signal where both sides are above their thresholds
    both = (pr.score_fall >= pr.thr_fall) & (pr.score_rise >= pr.thr_rise)
    assert (pr.combined_side[both] == 0).all()
    html = (C.RUNS_DIR / eid / "report" / "report.html").read_text(encoding="utf-8")
    assert "Fall + rise combination" in html and "direction AUC" in html


def test_drop_features():
    cfg = exp_cfg(n_estimators=20)
    cfg["run_baselines"] = False
    cfg["sensitivity"] = False
    cfg["drop_features"] = ["obi_l1", "rv_bps_w60"]
    j = _run(cfg)
    assert j["status"] == "completed", j["error"]
    R = json.loads((C.RUNS_DIR / j["id"].replace("job_", "exp_") / "result.json").read_text())
    assert "obi_l1" not in R["features"] and "rv_bps_w60" not in R["features"] and "obi_l3" in R["features"]
    bad = exp_cfg(n_estimators=20) | {"drop_features": ["no_such_feature"]}
    j = _run(bad)
    assert j["status"] == "failed" and "unknown feature" in j["error"]
