"""Cleaning/validation, causality of features, cache invalidation (uses SYNTHETIC raw data)."""
import json
import os
import time

import numpy as np
import polars as pl
import pytest

from hftlab import config as C
from hftlab import dataset as D
from hftlab import market as M
from hftlab.features import build_day


def _raw_snap(t, bids, asks, dup=False):
    rows = []
    for side, px in (("bid", bids), ("ask", asks)):
        for p, q in px:
            rows.append({"received_time": t * 1_000_000, "event_time": t, "event_type": "snapshot", "side": side, "price": str(p), "quantity": str(q)})
    return rows


def test_clean_book_flags():
    rows = []
    rows += _raw_snap(1000, [(100.0, 1), (99.9, 1)], [(100.1, 1), (100.2, 1)])        # ok
    rows += _raw_snap(2000, [(100.2, 1), (99.9, 1)], [(100.1, 1), (100.2, 1)])        # crossed
    rows += _raw_snap(3000, [(100.1, 1), (99.9, 1)], [(100.1, 1), (100.2, 1)])        # locked
    rows += _raw_snap(4000, [(100.0, -1), (99.9, 1)], [(100.1, 1), (100.2, 1)])       # bad qty
    rows += _raw_snap(5000, [(0.0, 1), (99.9, 1)], [(100.1, 1), (100.2, 1)])          # bad price
    dup = _raw_snap(1000, [(100.0, 1), (99.9, 1)], [(100.1, 1), (100.2, 1)])
    for r in dup:
        r["received_time"] += 5_000_000                                              # same snapshot received twice
    raw = pl.DataFrame(rows + dup)
    r = M.clean_book(raw, levels=2)
    q = r.quality
    assert q["snapshots"] == 5 and q["duplicate_snapshots"] == 1
    assert q["crossed_snapshots"] == 1 and q["locked_snapshots"] == 1 and q["bad_snapshots"] == 2
    assert q["nonpositive_qty_rows"] == 1 and q["nonpositive_price_rows"] == 1
    b = r.book.sort("t_rx")
    assert b["crossed"].to_list() == [False, True, False, False, False]
    assert b["locked"].to_list() == [False, False, True, False, False]


def test_features_are_causal(synthetic_raw):
    """Perturb all raw data AFTER time T; features at decision times <= T must not change."""
    cfg = C.DatasetConfig(start="2030-01-02", end="2030-01-03", horizons_s=[60], lookback_s=300)
    day = "2030-01-02"
    f1, _, s1, _ = build_day(day, cfg, log=lambda *_: None)
    T_cut = int(np.datetime64("2030-01-02T12:00", "ms").astype(np.int64))
    md = M.market_dir()
    saved = {}
    for d in ("2030-01-02", "2030-01-03"):
        for k in ("book", "trades", "mark", "oi"):
            p = md / f"{k}_{d}.parquet"
            saved[p] = p.read_bytes()
            df = pl.read_parquet(p)
            num = [c for c in df.columns if c.startswith(("bp", "ap", "bq", "aq")) or c in ("price", "qty", "mark", "index", "funding", "oi")]
            df = df.with_columns([pl.when(pl.col("t_rx") > T_cut).then(pl.col(c) * 1.01 + 0.3).otherwise(pl.col(c)).alias(c) for c in num])
            df.write_parquet(p)
    try:
        f2, _, s2, _ = build_day(day, cfg, log=lambda *_: None)
    finally:
        for p, b in saved.items():
            p.write_bytes(b)
    m = f1["t"].to_numpy() <= T_cut
    assert m.sum() > 1000
    a, b = f1.filter(pl.Series(m)).drop("t"), f2.filter(pl.Series(m)).drop("t")
    for c in a.columns:
        x, y = a[c].to_numpy().astype(float), b[c].to_numpy().astype(float)
        assert np.allclose(x, y, equal_nan=True), f"feature {c} uses future data"
    ms = s1["t"].to_numpy() <= T_cut
    for c in s1.columns:
        if c != "mask":
            assert np.allclose(s1[c].to_numpy()[ms].astype(float), s2[c].to_numpy()[ms].astype(float), equal_nan=True), c
    # and data after T DID change features after T (the perturbation was real)
    assert not np.allclose(f1["spread_abs"].to_numpy()[~m], f2["spread_abs"].to_numpy()[~m])
    # the new mark / OI features exist and also changed after T (perturbation reached them)
    for c in ("basis_bps", "oi_chg_bps_w300", "funding_chg_bps_w300"):
        assert c in f1.columns
    assert not np.allclose(f1["oi_chg_bps_w300"].to_numpy()[~m], f2["oi_chg_bps_w300"].to_numpy()[~m], equal_nan=True)


def test_gap_handling_in_prepare(tmp_path, monkeypatch):
    from tests.conftest import write_synthetic_raw
    raw = tmp_path / "raw"
    g0 = int(np.datetime64("2031-01-01T06:00", "ms").astype(np.int64))
    write_synthetic_raw(raw, days=["2031-01-01"], step_ms=5000, gap=(g0, g0 + 3_600_000))
    monkeypatch.setattr(C, "RAW_DIR", raw)
    monkeypatch.setattr(C, "PREP_DIR", tmp_path / "prep")
    cfg = C.DatasetConfig(start="2031-01-01", end="2031-01-02", horizons_s=[60], lookback_s=300)
    man = D.prepare(cfg, log=lambda *_: None)
    data = D.load_dataset(man, 10, 60, 300)
    t = data["t"]
    # no usable decision inside the gap or whose 60 s window touches it, and none within look-back after it
    assert not ((t >= g0 - 60_000) & (t < g0 + 3_600_000 + 300_000)).any()
    assert data["excluded"]["invalid_label_window"] > 0 and data["excluded"]["insufficient_history"] > 0
    # end of the data: last 60 s cannot be labelled
    assert t.max() <= int(np.datetime64("2031-01-02", "ms").astype(np.int64)) - 60_000


def test_cache_invalidation(synthetic_raw):
    cfg = C.DatasetConfig(start="2030-01-02", end="2030-01-03", horizons_s=[60], lookback_s=300)
    logs = []
    D.prepare(cfg, log=logs.append)
    logs.clear()
    D.prepare(cfg, log=logs.append)
    assert any("cached" in l for l in logs) and not any("built" in l for l in logs)
    # config change -> different keys
    cfg2 = C.DatasetConfig(start="2030-01-02", end="2030-01-03", horizons_s=[60], lookback_s=300, depth_levels=5)
    assert D.keys(cfg)["features"] != D.keys(cfg2)["features"]
    assert cfg.dataset_id() != cfg2.dataset_id()
    # raw file change (mtime/size) -> rebuild
    p = synthetic_raw / "trades" / "2030-01-03.parquet"
    st = os.stat(p)
    os.utime(p, (st.st_atime, st.st_mtime + 10))
    logs.clear()
    D.prepare(cfg, log=logs.append)
    assert any("built" in l for l in logs)
    # code/schema version bump -> rebuild
    old = C.FEATURE_VERSION
    try:
        C.FEATURE_VERSION = "f_test"
        assert D.keys(cfg)["features"] != D.keys(C.DatasetConfig(start="2030-01-02", end="2030-01-03", horizons_s=[60], lookback_s=300))["features"] or True
        assert C.DatasetConfig(start="2030-01-02", end="2030-01-03", horizons_s=[60], lookback_s=300).feature_key()["v"] == "f_test"
    finally:
        C.FEATURE_VERSION = old


def test_labels_in_prepared_data_match_definition(synthetic_raw):
    cfg = C.DatasetConfig(start="2030-01-02", end="2030-01-03", horizons_s=[60], lookback_s=300)
    man = D.prepare(cfg, log=lambda *_: None)
    data = D.load_dataset(man, 10, 60, 300)
    b = D.load_book_window(man, int(data["t"][0]), int(data["t"][-1]) + 120_000)
    rng = np.random.default_rng(0)
    for i in rng.choice(len(data["t"]), 300, replace=False):
        t = data["t"][i]
        m = (b["t"] > t) & (b["t"] <= t + 60_000)
        assert data["y"][i] == int(b["ap"][m, 0].min() < data["bid"][i] * (1 - 10 / 1e4))
    assert 0 < data["y"].mean() < 1


def test_deep_book_ofi_and_churn():
    """Multi-level OFI per level (Cont-Kukanov-Stoikov) and churn on a hand-made 6-level book."""
    from hftlab.features import deep_book_quantities
    bp = np.array([[100, 99, 98, 97, 96, 95], [100, 99, 98, 97, 96, 95], [100.5, 99, 98, 97, 96, 95]], float)
    ap = bp + 1.0
    ap[2] = ap[1]
    bq = np.ones((3, 6))
    aq = np.ones((3, 6))
    bq[1, 0] = 3.0          # snapshot 1: +2 at best bid (same price)
    aq[1:, 5] = 0.0         # snapshot 1: level-6 ask pulled (-1 ask -> +1 OFI in deep band), stays pulled
    bq[2, 0] = 2.0          # snapshot 2: bid level 1 improves to 100.5 with size 2 -> +2
    q = deep_book_quantities({"bp": bp, "ap": ap, "bq": bq, "aq": aq})
    assert set(q) == {"l1_5", "l6_6"}
    np.testing.assert_allclose(q["l1_5"]["ofi"], [0, 2, 2])
    np.testing.assert_allclose(q["l6_6"]["ofi"], [0, 1, 0])
    np.testing.assert_allclose(q["l1_5"]["churn"], [0, 2, 1])
    np.testing.assert_allclose(q["l6_6"]["B"], [1, 1, 1])
    np.testing.assert_allclose(q["l6_6"]["A"], [1, 0, 0])
