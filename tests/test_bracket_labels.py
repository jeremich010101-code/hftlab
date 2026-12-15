"""Bracket (triple-barrier) label: first-crossing search vs a brute-force loop, and semantics."""
import numpy as np
import pytest

from hftlab import config as C
from hftlab.labels import (OUT_SL, OUT_TIME, OUT_TP, BracketBook, RangeMin, bracket_outcome, first_hit,
                           forward_min_ask, label_from_min_ask)


def _brute(snap_t, bid, ask, t, ref, H, d, k, side):
    out = []
    for ti, r in zip(t, ref):
        w = np.flatnonzero((snap_t > ti) & (snap_t <= ti + H))
        res = OUT_TIME if len(w) else -1
        for j in w:
            if side < 0:
                if ask[j] < np.round(r - r * d / 1e4, 9):
                    res = OUT_TP; break
                if k is not None and ask[j] >= np.round(r + r * d * k / 1e4, 9):
                    res = OUT_SL; break
            else:
                if bid[j] > np.round(r + r * d / 1e4, 9):
                    res = OUT_TP; break
                if k is not None and bid[j] <= np.round(r - r * d * k / 1e4, 9):
                    res = OUT_SL; break
        out.append(res)
    return np.array(out)


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("k", [None, 0.5, 1.0, 1.5])
def test_matches_brute_force(seed, k):
    rng = np.random.default_rng(seed)
    n = 700
    snap_t = np.cumsum(rng.integers(1, 3000, n)).astype(np.int64)
    mid = 5000 + np.cumsum(rng.normal(0, 1.2, n))
    bid, ask = np.round(mid - 0.1, 1), np.round(mid + 0.1, 1)
    t = np.sort(rng.integers(snap_t[0], snap_t[-1] - 60_000, 300)).astype(np.int64)
    kk = np.searchsorted(snap_t, t, side="right") - 1
    bk = BracketBook(snap_t, bid, ask)
    for side, ref in ((-1, bid[kk]), (1, ask[kk])):
        got = bracket_outcome(bk, t, ref, 60_000, 10, k, side)["outcome"]
        exp = _brute(snap_t, bid, ask, t, ref, 60_000, 10, k, side)
        assert (got == exp).all()


def test_first_hit_basic():
    x = np.array([5, 4, 6, 1, 7, 0, 9.0])
    lv = RangeMin(x, np.minimum).levels
    f = first_hit(lv, np.array([0, 4, 0, 6]), np.array([6, 6, 2, 6]), np.array([2, 2, 2, 2.0]), lambda v, th: v < th)
    assert f.tolist() == [3, 5, -1, -1]


def test_stop_first_is_zero_and_touch_still_one():
    # short from bid 10000, d=10 -> target 9990, stop 10010. Ask spikes to 10010 first, then drops to 9980.
    snap_t = np.array([0, 1000, 2000, 3000, 20000], np.int64)
    ask = np.array([10001, 10010, 9980, 10001, 10001.0])
    bid = ask - 1
    bk = BracketBook(snap_t, bid, ask)
    o = bracket_outcome(bk, np.array([0]), np.array([10000.0]), 10_000, 10, 1.0, -1)
    assert o["outcome"][0] == OUT_SL
    assert o["gross_bps"][0] == pytest.approx(-10)
    r = forward_min_ask(snap_t, ask, np.array([0]), 10_000, 1e9)
    assert label_from_min_ask(np.array([10000.0]), r["min_ask"], r["valid"], 10)[0] == 1   # touch label says win
    # no stop -> bracket == touch
    assert bracket_outcome(bk, np.array([0]), np.array([10000.0]), 10_000, 10, None, -1)["outcome"][0] == OUT_TP


def test_timeout_gross_uses_last_price_in_window():
    snap_t = np.array([0, 1000, 5000, 11000], np.int64)
    ask = np.array([10001, 10003, 9995, 9000.0])
    bk = BracketBook(snap_t, ask - 1, ask)
    o = bracket_outcome(bk, np.array([0]), np.array([10000.0]), 10_000, 10, 1.0, -1)
    assert o["outcome"][0] == OUT_TIME
    assert o["gross_bps"][0] == pytest.approx(5)        # short from 10000 covered at 9995


def _base(**kw):
    ds = C.DatasetConfig(start="2030-01-01", end="2030-01-05", sample_step_s=5)
    return dict(dataset=ds) | kw


def test_config_requires_matching_bracket():
    C.ExperimentConfig(**_base())
    with pytest.raises(ValueError, match="bracket"):
        C.ExperimentConfig(**_base(backtest=C.BacktestConfig(stop_mult=1.5)))
    with pytest.raises(ValueError, match="bracket"):
        C.ExperimentConfig(**_base(backtest=C.BacktestConfig(time_exit_s=60)))
    C.ExperimentConfig(**_base(label=C.LabelConfig(kind="touch"), backtest=C.BacktestConfig(stop_mult=1.5)))
    C.ExperimentConfig(**_base(label=C.LabelConfig(stop_mult=1.5), backtest=C.BacktestConfig(stop_mult=1.5)))


def test_decision_step_must_divide():
    C.ExperimentConfig(**_base(decision_step_s=60))
    with pytest.raises(ValueError, match="decision_step_s"):
        C.ExperimentConfig(**_base(decision_step_s=62))


def test_old_configs_read_as_touch():
    old = C.ExperimentConfig(**_base(label=C.LabelConfig(kind="touch"), backtest=C.BacktestConfig(stop_mult=1.5))).model_dump()
    del old["label"]["kind"], old["label"]["stop_mult"], old["decision_step_s"]
    c = C.stored_experiment_config(old)
    assert c.label.kind == "touch" and c.label.stop_mult == 1.5 and c.decision_step_s is None


def test_label_reference_next_snapshot(monkeypatch):
    """entry_book=next: reference = first snapshot after t + latency, window starts there."""
    import polars as pl
    from hftlab import dataset as D
    from hftlab import market as M
    snap_t = np.array([0, 5400, 10_800, 16_200], np.int64)
    bid = np.array([10000, 10012, 10024, 10024.0])
    ask = bid + 0.1
    monkeypatch.setattr(M, "raw_days", lambda **k: ["1970-01-01"])
    monkeypatch.setattr(D, "_top_of_book", lambda cfg, day: pl.DataFrame({"t": snap_t, "bid": bid, "ask": ask}))
    man = {"config": C.DatasetConfig(start="2030-01-01", end="2030-01-05").model_dump()}
    t = np.array([3000], np.int64)
    a = D.bracket_labels(man, t, np.array([10000.0]), np.array([10000.1]), np.array([True]), 20, 60, 1.0, "asof")
    n = D.bracket_labels(man, t, np.array([10000.0]), np.array([10000.1]), np.array([True]), 20, 60, 1.0, "next", 500)
    assert a["y_rise"][0] == 1                     # stale reference 10000.1: +23.9 bps by 10_800 -> win
    assert n["y_rise"][0] == 0                     # reference = ask at 5400 (10012.1): +11.98 bps, no target
    assert n["gross_rise_bps"][0] == pytest.approx((10024 / 10012.1 - 1) * 1e4)
