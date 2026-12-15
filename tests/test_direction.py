"""Rise label (mirror of the fall label) and fall + rise combination rules."""
import numpy as np
import pytest

from hftlab import config as C
from hftlab.direction import apply_rule, direction_diagnostics, fit_rule, logit
from hftlab.labels import make_rise_labels, rise_target_price


def _rise(snap_t, bid, t, ask_t, d=10, H=10, gap=100, end=None):
    snap_t = np.asarray(snap_t, np.int64)
    bid = np.asarray(bid, float)
    return make_rise_labels(snap_t, bid, bid + 0.1, np.asarray(t, np.int64), np.asarray(ask_t, float), d, H, gap, end)


def test_rise_target_and_strict_inequality():
    assert rise_target_price(np.array([10000.0]), 15)[0] == pytest.approx(10015.0)
    T = [0, 1000, 2000, 11000, 12000]
    y, v, _ = _rise(T, [9999, 10010.0, 9999, 9999, 9999], [0], [10000.0])
    assert v[0] and y[0] == 0                         # bid exactly at ask*(1+10bps) = 10010 is NOT a hit
    y, v, _ = _rise(T, [9999, 10010.01, 9999, 9999, 9999], [0], [10000.0])
    assert v[0] and y[0] == 1


def test_rise_window_boundaries():
    T = [0, 5000, 10000, 10001, 20000]
    y, v, _ = _rise(T, [11000, 9999, 9999, 9999, 9999], [0], [10000.0], H=10)
    assert v[0] and y[0] == 0                         # at t excluded
    y, v, _ = _rise(T, [9999, 9999, 11000, 9999, 9999], [0], [10000.0], H=10)
    assert v[0] and y[0] == 1                         # at t+H included
    y, v, _ = _rise(T, [9999, 9999, 9999, 11000, 9999], [0], [10000.0], H=10)
    assert v[0] and y[0] == 0                         # after t+H excluded


def test_rise_invalid_windows_match_fall_rules():
    y, v, r = _rise([0, 1000, 50_000, 60_000], [9999] * 4, [0], [10000.0], H=20, gap=5)
    assert not v[0] and np.isnan(y[0]) and r[0] == 4
    y, v, r = _rise([0, 1000, 2000], [9999] * 3, [0], [10000.0], H=10)
    assert not v[0] and r[0] == 2


def cc(**kw):
    return C.CombineConfig(**({"top_quantile": 0.1} | kw))


def test_exclusive_rule():
    rng = np.random.default_rng(0)
    vf, vr = rng.random(1000), rng.random(1000)
    r = fit_rule(vf, vr, cc())
    pf = np.array([0.95, 0.10, 0.95, 0.10])
    pr = np.array([0.10, 0.95, 0.95, 0.10])
    side, _ = apply_rule(pf, pr, r, cc())
    assert side.tolist() == [-1, 1, 0, 0]             # both fire -> skip


def test_stronger_rule_breaks_ties_by_validation_rank():
    rng = np.random.default_rng(1)
    vf, vr = rng.random(1000), rng.random(1000) * 0.5     # rise model on a different scale
    r = fit_rule(vf, vr, cc(rule="stronger"))
    side, _ = apply_rule(np.array([0.92]), np.array([0.499]), r, cc(rule="stronger"))
    assert side[0] == 1                                  # 0.499 is a more extreme rise score than 0.92 is for fall


def test_difference_rule_and_gate():
    rng = np.random.default_rng(2)
    vf, vr = rng.random(2000), rng.random(2000)
    c = cc(rule="difference")
    r = fit_rule(vf, vr, c)
    side, _ = apply_rule(np.array([0.99, 0.01, 0.5]), np.array([0.01, 0.99, 0.5]), r, c)
    assert side.tolist() == [-1, 1, 0]
    c2 = cc(rule="difference", vol_gate_quantile=0.999)
    r2 = fit_rule(vf, vr, c2)
    side2, _ = apply_rule(np.array([0.6]), np.array([0.01]), r2, c2)
    assert side2[0] == 0                                 # strong direction but max score below the activity gate


def test_side_restriction():
    rng = np.random.default_rng(3)
    vf, vr = rng.random(500), rng.random(500)
    c = cc(sides="short_only")
    side, _ = apply_rule(np.array([0.99, 0.01]), np.array([0.01, 0.99]), fit_rule(vf, vr, c), c)
    assert side.tolist() == [-1, 0]


def test_direction_auc_detects_direction_not_volatility():
    rng = np.random.default_rng(4)
    n = 20000
    vol = rng.random(n)
    fall_hit = (rng.random(n) < 0.1 * vol).astype(int)
    rise_hit = ((rng.random(n) < 0.1 * vol) & (fall_hit == 0)).astype(int)
    # volatility-only models: both scores = vol -> direction AUC ~ 0.5 despite good per-side AUC
    d = direction_diagnostics(fall_hit, rise_hit, vol, vol, 0.9, 0.9)
    assert abs(d["direction_auc"] - 0.5) < 0.03 and d["both_fire_share_of_fires"] == pytest.approx(1.0)
    # models that know the direction
    pf = np.where(fall_hit == 1, 0.8, 0.2) + rng.normal(0, 0.05, n)
    pr = np.where(rise_hit == 1, 0.8, 0.2) + rng.normal(0, 0.05, n)
    d2 = direction_diagnostics(fall_hit, rise_hit, np.clip(pf, 0.01, 0.99), np.clip(pr, 0.01, 0.99), 0.5, 0.5)
    assert d2["direction_auc"] > 0.95


def test_logit_is_finite():
    assert np.isfinite(logit(np.array([0.0, 1.0, 0.5]))).all()
