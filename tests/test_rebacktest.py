"""Re-backtest from saved predictions (no retraining) on SYNTHETIC data: with no overrides it must reproduce the
experiment's own backtest exactly, for every split mode / label side; overrides must change the result."""
import json

import pytest

from hftlab import config as C
from hftlab import store
from hftlab.rebacktest import rebacktest, rebacktest_many
from hftlab.worker import run_job
from tests.test_e2e_jobs import exp_cfg

ROLL = {"mode": "rolling", "roll_train_s": 2 * 86400, "roll_test_s": 21600, "holdout_frac": 0.3, "embargo_s": 30}


@pytest.fixture(scope="module", autouse=True)
def _db(synthetic_raw):
    store.init()


def _exp(side="fall", split=None, **bt):
    cfg = exp_cfg(n_estimators=30)
    cfg["sensitivity"] = False
    cfg["label"]["side"] = side
    cfg["backtest"].update(bt)
    if side == "both":
        cfg["combine"] = {"rule": "exclusive", "top_quantile": 0.1}
    if split:
        cfg["split"] = split
    jid = store.add_job("experiment", C.ExperimentConfig(**cfg).model_dump())
    job = store.claim_next()
    run_job(job)
    assert store.get_job(jid)["status"] == "completed", store.get_job(jid)["error"]
    return jid.replace("job_", "exp_")


@pytest.mark.parametrize("side,split", [("fall", None), ("rise", None), ("fall", ROLL), ("both", None), ("both", ROLL)])
def test_no_override_reproduces_experiment(side, split):
    eid = _exp(side, split, top_quantile=0.1)
    R = json.loads((C.RUNS_DIR / eid / "result.json").read_text())
    r = rebacktest_many(eid, {"orig": {}}, roles="all", save=True, log=lambda *a: None)
    assert len(r["table"])
    for _, row in r["table"].iterrows():
        s = R["backtest"][row.role][row.partition]["summary"]
        assert row.trades == s["trades"], (row.role, row.partition)
        assert row.net == pytest.approx(s.get("net", 0.0), abs=1e-9), (row.role, row.partition)
    assert (C.RUNS_DIR / eid / "rebacktests" / r["rebacktest_id"] / "summary.csv").exists()


def test_overrides_change_result_and_validate():
    eid = _exp(top_quantile=0.2)
    r = rebacktest_many(eid, {"base": {}, "fee0": {"fees": {"taker_bps": 0.0}}, "fee5": {"fees": {"taker_bps": 5.0}},
                              "tq05": {"top_quantile": 0.05}}, partitions=("val",), save=False, log=lambda *a: None)
    t = r["table"].set_index("variant")
    assert t.loc["base", "trades"] > 0
    assert t.loc["fee0", "trades"] == t.loc["base", "trades"] == t.loc["fee5", "trades"]
    assert t.loc["fee0", "net"] > t.loc["base", "net"] > t.loc["fee5", "net"]
    assert t.loc["fee0", "gross"] == pytest.approx(t.loc["base", "gross"])
    assert t.loc["tq05", "threshold"] > t.loc["base", "threshold"]
    with pytest.raises(Exception):
        rebacktest(eid, {"stop_mult": 7.0}, save=False, log=lambda *a: None)


def test_rolling_refuses_unrecoverable_threshold_change():
    eid = _exp(split=ROLL)
    with pytest.raises(ValueError, match="inner-validation"):
        rebacktest(eid, {"top_quantile": 0.01}, partitions=("val",), save=False, log=lambda *a: None)
    r = rebacktest(eid, {"threshold_mode": "fixed", "threshold": 0.9}, partitions=("val",), save=False, log=lambda *a: None)
    assert r["table"].iloc[0]["threshold"] == 0.9
