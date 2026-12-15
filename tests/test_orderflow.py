"""Order-flow primitives (volume profile, footprint, CVD divergence), the orderflow feature group and the footprint chart."""
import numpy as np
import pytest

from hftlab import config as C
from hftlab import orderflow as OF


def _stats(h, x=0.0):
    out = np.empty(len(OF.PROFILE_COLS))
    h = np.asarray(h, float)
    OF.profile_stats(h, 0, len(h) - 1, x, 0.70, 1.5, 0.5, out)
    return dict(zip(OF.PROFILE_COLS, out))


def test_poc_value_area_hvn_lvn_hand_profile():
    # bins 0..8: two volume clusters (bins 2 and 6) with a thin bin between them (bin 4)
    h = [1, 4, 11, 4, 0, 5, 12, 5, 1]
    tot = sum(h)
    s = _stats(h, x=4.0)                      # reference price sits in the thin bin
    assert s["poc_dist_bps"] == 2.0           # POC = bin 6
    # value area grown from bin 6 by the larger neighbour: 6,5|7 ... until >= 70 % of 42.5
    a, b, _ = OF._value_area(np.asarray(h, float), 0, 8, 6, 0.70)
    assert sum(h[a:b + 1]) >= 0.7 * tot                     # covers >= 70 %
    assert (a, b) == (2, 8)   # 6 +7 +5 +8 +4 +3 = 27 < 30.1 -> +2 = 38
    assert s["vah_dist_bps"] == b + 0.5 - 4 and s["val_dist_bps"] == a - 0.5 - 4
    assert s["hvn_up_bps"] == 2.0 and s["hvn_dn_bps"] == 2.0     # HVNs at bins 6 and 2
    assert s["lvn_up_bps"] == 0.0                                # LVN at bin 4 (the price itself)
    assert s["vol_at_px"] < 0.3                                  # price is in a low-volume node
    assert s["vol_skew"] == pytest.approx((5 + 12 + 5 + 1 - (1 + 4 + 11 + 4)) / tot)


def test_value_area_single_bin_and_ties():
    s = _stats([0, 0, 7, 0, 0], x=2.0)
    assert s["poc_dist_bps"] == 0 and s["va_width_bps"] == 1
    s = _stats([3, 3, 3], x=1.0)              # ties: POC = lowest bin
    assert s["poc_dist_bps"] == -1.0


def _brute_profile(tt, tb, tq, T, Ts, X, nb):
    out = np.full((len(T), len(OF.PROFILE_COLS)), np.nan)
    for i in range(len(T)):
        m = (tt > Ts[i]) & (tt <= T[i])
        if not m.any():
            continue
        h = np.zeros(nb)
        np.add.at(h, tb[m], tq[m])
        lo, hi = tb[m].min(), tb[m].max()
        r = np.empty(len(OF.PROFILE_COLS))
        OF.profile_stats(h, lo, hi, X[i], 0.7, 1.5, 0.5, r)
        out[i] = r
    return out


def test_rolling_scans_match_brute_force():
    rng = np.random.default_rng(1)
    n = 3000
    tt = np.sort(rng.integers(0, 600_000, n)).astype(np.int64)
    tb = np.clip(np.round(np.cumsum(rng.normal(0, 0.4, n)) + 30), 0, 59).astype(np.int64)
    tq = rng.exponential(1, n)
    ts = np.where(rng.random(n) < 0.5, 1.0, -1.0)
    T = np.arange(0, 600_000, 7_000, dtype=np.int64)
    Ts = T - 60_000
    X = rng.uniform(20, 40, len(T))
    got = OF.profile_scan(tt, tb, tq, 60, T, Ts, X, 0.7, 1.5, 0.5)
    exp = _brute_profile(tt, tb, tq, T, Ts, X, 60)
    assert np.allclose(got, exp, equal_nan=True)
    fp = OF.footprint_scan(tt, tb, tq, ts, 60, T, Ts, 3.0)
    for i in (5, 40, 80):
        m = (tt > Ts[i]) & (tt <= T[i])
        buy, sell = np.zeros(60), np.zeros(60)
        np.add.at(buy, tb[m & (ts > 0)], tq[m & (ts > 0)])
        np.add.at(sell, tb[m & (ts < 0)], tq[m & (ts < 0)])
        assert np.allclose(fp[i], OF.footprint_stats(buy, sell, tb[m].min(), tb[m].max(), 3.0))


def test_footprint_diagonal_imbalance_stack():
    # buy aggressors at bins 1..3 each >= 3x the sell volume one bin lower -> buy stack of 3
    buy = np.array([0, 9, 9, 9, 0.0])
    sell = np.array([1, 1, 1, 5, 5.0])
    o = OF.footprint_stats(buy, sell, 0, 4, 3.0)
    assert o[0] == 3            # stack_buy (bins 1, 2, 3)
    assert o[1] == 1            # stack_sell: only bin 3 (sell 5 >= 3 x buy[4] = 0)
    assert o[2] == pytest.approx((3 - 1) / 5)


def test_footprint_sell_imbalance_rule():
    buy = np.array([0, 0, 1.0])
    sell = np.array([0, 6, 0.0])
    o = OF.footprint_stats(buy, sell, 0, 2, 3.0)
    assert o[1] == 1            # bid[1] = 6 >= 3 x ask[2] = 3


def test_divergence_flags_new_high_without_cvd():
    mid = np.array([100, 101, 102, 101, 103.0])
    cvd = np.array([0, 5, 10, 8, 6.0])        # price new high at the end, CVD below its window high
    vol = np.full(5, 10.0)
    d = OF.divergence(mid, cvd, vol, 5)
    assert d["bear"][-1] == pytest.approx((10 - 6) / 10)
    assert d["bull"][-1] == 0
    assert d["bear"][2] == 0                  # new high confirmed by CVD
    assert d["pos_gap"][-1] == pytest.approx(1 - 0.6)


def test_orderflow_group_columns(synthetic_raw):
    from hftlab.features import build_day
    cfg = C.DatasetConfig(start="2030-01-02", end="2030-01-03", horizons_s=[60], lookback_s=600, feature_groups=["orderflow"])
    f, _, _, info = build_day("2030-01-02", cfg, log=lambda *_: None)
    cols = [c for c in f.columns if c.startswith("of_")]
    assert "of_vp_w300_poc_dist_bps" in cols and "of_vp_sess_va_pos" in cols and "of_vp_prev_hvn_up_bps" in cols
    assert "of_fp_w60_stack_buy" in cols and "of_cvd_sess_imb" in cols and "of_div_bear_w600" in cols
    assert info["feature_windows"]["of_vp_w600_poc_dist_bps"] == 600 and info["feature_windows"]["of_vp_sess_poc_dist_bps"] == 0
    x = f["of_vp_w300_poc_dist_bps"].to_numpy()
    assert np.isfinite(x).mean() > 0.9
    assert "of" in cfg.feature_key() and "of" not in C.DatasetConfig(start="2030-01-02", end="2030-01-03",
                                                                     feature_groups=["book"]).feature_key()


def test_footprint_chart_builds(synthetic_raw):
    from hftlab import footprint as FP
    fp = FP.build(C.DEFAULT_INSTRUMENT, "2030-01-02T10:00", "2030-01-02T11:00", bar_s=600)
    assert fp["nbar"] == 6 and fp["bid"].shape == fp["ask"].shape
    assert np.isclose(fp["bid"].sum() + fp["ask"].sum(), fp["vol"].sum())
    assert np.isclose(fp["cvd"][-1], fp["delta"].sum())
    va_lo, va_hi = fp["va"]
    assert fp["profile"][va_lo:va_hi + 1].sum() >= 0.7 * fp["profile"].sum()
    html = FP.render(fp)
    assert html.startswith("<!doctype html>") and "<svg" in html and "POC" in html


def test_orderflow_param_overrides_keys():
    kw = dict(start="2030-01-02", end="2030-01-03", horizons_s=[60], lookback_s=600)
    base = C.DatasetConfig(**kw)
    # empty / all-null overrides and overrides without the orderflow group are normalised away: ids unchanged
    for of in ({}, {"imb_ratio": None}):
        assert C.DatasetConfig(**kw, orderflow=of).dataset_id() == base.dataset_id()
    nog = C.DatasetConfig(**kw, feature_groups=["book"], orderflow={"imb_ratio": 4})
    assert nog.orderflow is None and nog.dataset_id() == C.DatasetConfig(**kw, feature_groups=["book"]).dataset_id()
    o = C.DatasetConfig(**kw, orderflow={"imb_ratio": 4, "vp_bin_bps": 1.0})
    assert o.orderflow_params() == C.orderflow_params(o.instrument) | {"imb_ratio": 4, "vp_bin_bps": 1.0}
    assert o.feature_key() != base.feature_key() and o.dataset_id() != base.dataset_id()
    with pytest.raises(ValueError):
        C.DatasetConfig(**kw, orderflow={"va_frac": 2})
    with pytest.raises(ValueError):
        C.DatasetConfig(**kw, orderflow={"bogus": 1})


def test_orderflow_override_changes_features(synthetic_raw):
    from hftlab.features import build_day
    kw = dict(start="2030-01-02", end="2030-01-03", horizons_s=[60], lookback_s=300, feature_groups=["orderflow"])
    f1 = build_day("2030-01-02", C.DatasetConfig(**kw), log=lambda *_: None)[0]
    f2 = build_day("2030-01-02", C.DatasetConfig(**kw, orderflow={"imb_ratio": 1.2}), log=lambda *_: None)[0]
    a, b = f1["of_fp_w60_imb_net"].to_numpy(), f2["of_fp_w60_imb_net"].to_numpy()
    assert not np.allclose(np.nan_to_num(a), np.nan_to_num(b))


def test_footprint_endpoint(synthetic_raw):
    from fastapi.testclient import TestClient
    from hftlab.server import app
    c = TestClient(app)
    r = c.get("/api/footprint", params={"start": "2030-01-02T10:00", "end": "2030-01-02T11:00", "bar_s": 600})
    assert r.status_code == 200 and "<svg" in r.text
    assert c.get("/api/footprint", params={"start": "2030-01-02T00:00", "end": "2030-01-03T00:00", "bar_s": 60}).status_code == 400
    assert c.get("/api/footprint", params={"start": "2030-01-02T11:00", "end": "2030-01-02T10:00"}).status_code == 400
    o = c.get("/api/options").json()
    assert set(o["orderflow_fields"]) == set(C.ORDERFLOW_DEFAULT) and o["orderflow_defaults"]["xyz:SP500"]["fp_bin_bps"] == 0.25
