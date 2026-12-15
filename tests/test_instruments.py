"""Instrument option: default (xyz:SP500) keys/paths unchanged; other instruments read their own raw dir,
use separate caches and their own default fee. SYNTHETIC data only."""
import numpy as np
import pytest

from hftlab import config as C
from hftlab import dataset as D
from hftlab import market as M
from tests.conftest import write_synthetic_raw

DAY = ["2032-03-01", "2032-03-02"]


def _cfg(**kw):
    return C.DatasetConfig(start="2032-03-01", end="2032-03-02", horizons_s=[60], lookback_s=300, **kw)


def test_default_instrument_keys_unchanged():
    cfg = _cfg()
    assert cfg.instrument == "xyz:SP500"
    # pre-instrument cache keys / dataset ids: no instrument entry in the hashed dicts
    assert "inst" not in cfg.feature_key() and "inst" not in D.keys(cfg)["_labels"] and "inst" not in D.keys(cfg)["_seq"]
    legacy = cfg.model_dump()
    legacy.pop("instrument")
    legacy.pop("orderflow")      # pre-orderflow-params configs have no such key
    assert cfg.dataset_id() == "ds_" + C.stable_hash(legacy)
    assert C.DatasetConfig(**legacy).dataset_id() == cfg.dataset_id()   # old manifests load as xyz:SP500
    assert M.market_dir().name == C.MARKET_VERSION


def test_btc_keys_paths_and_fee(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "HL_DIR", tmp_path / "hl")
    a, b = _cfg(), _cfg(instrument="BTC")
    assert a.dataset_id() != b.dataset_id()
    for n in ("features", "labels", "seq"):
        assert D.keys(a)[n] != D.keys(b)[n]
    assert C.raw_dir_for("BTC") == tmp_path / "hl" / "BTC"
    assert M.market_dir("BTC").name == C.MARKET_VERSION + "_BTC"
    with pytest.raises(ValueError):
        _cfg(instrument="DOGE")
    # fee: instrument default unless the rate is given explicitly
    e = C.ExperimentConfig(dataset=b, label={"horizon_s": 60})
    assert e.backtest.fees.taker_bps == C.INSTRUMENTS["BTC"]["fee_bps"] and "BTC" in e.backtest.fees.source
    e2 = C.ExperimentConfig(dataset=b, label={"horizon_s": 60}, backtest={"fees": {"taker_bps": 1.5}})
    assert e2.backtest.fees.taker_bps == 1.5
    assert C.ExperimentConfig(dataset=a, label={"horizon_s": 60}).backtest.fees.taker_bps == 0.9
    # round trip (rerun / rebacktest reload the dumped config) keeps the resolved fee
    assert C.ExperimentConfig(**e.model_dump()).backtest.fees.taker_bps == e.backtest.fees.taker_bps


def test_btc_prepare_reads_own_raw_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "HL_DIR", tmp_path / "hl")
    monkeypatch.setattr(C, "RAW_DIR", tmp_path / "raw_sp")         # SP500 raw dir empty for these days
    monkeypatch.setattr(C, "PREP_DIR", tmp_path / "prep")
    write_synthetic_raw(tmp_path / "hl" / "BTC", days=DAY, step_ms=5000, seed=3)
    assert M.raw_days(inst="BTC") == DAY and M.raw_days() == []
    assert M.available_range(inst="BTC")["instrument"] == "BTC"
    with pytest.raises(ValueError):
        D.prepare(_cfg(), log=lambda *_: None)                      # nothing for xyz:SP500
    man = D.prepare(_cfg(instrument="BTC"), log=lambda *_: None)
    assert man["instrument"] == "BTC" and man["config"]["instrument"] == "BTC"
    assert (tmp_path / "prep" / "market" / (C.MARKET_VERSION + "_BTC") / f"book_{DAY[0]}.parquet").exists()
    assert not (tmp_path / "prep" / "market" / C.MARKET_VERSION / f"book_{DAY[0]}.parquet").exists()
    data = D.load_dataset(man, 10, 60, 300, kind="bracket", stop_mult=1.0)
    assert data["kept"] > 0 and np.isin(data["y"], [0, 1]).all()
    bw = D.load_book_window(man, int(data["t"][0]), int(data["t"][0]) + 600_000)
    assert len(bw["t"]) > 0
    assert any("BTC" in w for w in man["warnings"])


def test_sol_registered(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "HL_DIR", tmp_path / "hl")
    assert C.raw_dir_for("SOL") == tmp_path / "hl" / "SOL"
    b = _cfg(instrument="SOL")
    assert b.dataset_id() not in (_cfg().dataset_id(), _cfg(instrument="BTC").dataset_id())
    assert M.market_dir("SOL").name == C.MARKET_VERSION + "_SOL"
    e = C.ExperimentConfig(dataset=b, label={"horizon_s": 60})
    assert e.backtest.fees.taker_bps == C.INSTRUMENTS["SOL"]["fee_bps"]


def test_arbitrary_target_bps():
    ds = _cfg()
    for v, want in ((15, 15), (15.0, 15), (7.5, 7.5), (11, 11), (0.3, 0.3), (120, 120)):
        e = C.ExperimentConfig(dataset=ds, label={"horizon_s": 60, "target_bps": v})
        assert e.label.target_bps == want and type(e.label.target_bps) is type(want)
        assert e.resolved_backtest()["target_bps"] == float(want)
    # whole numbers dump as ints, so experiment configs of earlier runs are unchanged
    assert C.ExperimentConfig(dataset=ds, label={"horizon_s": 60}).model_dump()["label"]["target_bps"] == 15
    for bad in (0, -1, 501, float("nan")):
        with pytest.raises(ValueError):
            C.ExperimentConfig(dataset=ds, label={"horizon_s": 60, "target_bps": bad})


def test_maker_fee_defaults_and_legacy_configs():
    a = C.DatasetConfig(start="2026-09-14", end="2026-09-21")
    e = C.ExperimentConfig(dataset=a, label={"horizon_s": 60})
    assert e.backtest.exit_fill == "limit" and e.backtest.fees.maker_bps == C.INSTRUMENTS["xyz:SP500"]["maker_fee_bps"]
    b = C.DatasetConfig(instrument="BTC", start="2026-09-14", end="2026-09-21")
    e = C.ExperimentConfig(dataset=b, label={"horizon_s": 60})
    assert e.backtest.fees.taker_bps == 4.5 and e.backtest.fees.maker_bps == 1.5
    e = C.ExperimentConfig(dataset=b, label={"horizon_s": 60}, backtest={"fees": {"maker_bps": -0.1}})
    assert e.backtest.fees.maker_bps == -0.1 and e.backtest.fees.taker_bps == 4.5
    # a config stored before 2026-11-10 (no exit_fill, no maker_bps) re-runs as it ran: market exits, maker = taker
    d = C.ExperimentConfig(dataset=b, label={"horizon_s": 60}).model_dump()
    d["backtest"].pop("exit_fill")
    d["backtest"]["fees"].pop("maker_bps")
    old = C.stored_experiment_config(d)
    assert old.backtest.exit_fill == "market" and old.backtest.fees.maker_bps == old.backtest.fees.taker_bps == 4.5
    # a stored new-style config is kept
    new = C.stored_experiment_config(C.ExperimentConfig(dataset=b, label={"horizon_s": 60}).model_dump())
    assert new.backtest.exit_fill == "limit" and new.backtest.fees.maker_bps == 1.5
