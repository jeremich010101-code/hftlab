import numpy as np
import pytest

from hftlab.labels import RangeMin, bps_to_frac, forward_min_ask, make_labels, target_price


def test_bps_conversion():
    assert bps_to_frac(10) == pytest.approx(0.001)
    assert bps_to_frac(1) == pytest.approx(1e-4)
    assert target_price(np.array([10000.0]), 15)[0] == pytest.approx(9985.0)


def _lab(snap_t, ask, t, bid_t, d=10, H=10, gap=100, end=None):
    snap_t = np.asarray(snap_t, np.int64)
    ask = np.asarray(ask, float)
    return make_labels(snap_t, ask * 0, ask, np.asarray(t, np.int64), np.asarray(bid_t, float), d, H, gap, end)


def test_strict_inequality():
    # bid 10000, d=10 -> target 9990. Ask exactly 9990 is NOT a hit; 9989.99 is.
    T = [0, 1000, 2000, 11000, 12000]
    y, v, _ = _lab(T, [10001, 9990.0, 10001, 10001, 10001], [0], [10000.0])
    assert v[0] and y[0] == 0
    y, v, _ = _lab(T, [10001, 9989.99, 10001, 10001, 10001], [0], [10000.0])
    assert v[0] and y[0] == 1


def test_window_excludes_t_includes_t_plus_h():
    # a low ask AT t must not count; a low ask exactly at t+H must count; just after t+H must not
    T = [0, 5000, 10000, 10001, 20000]
    y, v, _ = _lab(T, [9000, 10001, 10001, 10001, 10001], [0], [10000.0], H=10)
    assert v[0] and y[0] == 0                      # at t excluded
    y, v, _ = _lab(T, [10001, 10001, 9000, 10001, 10001], [0], [10000.0], H=10)
    assert v[0] and y[0] == 1                      # at t+H included
    y, v, _ = _lab(T, [10001, 10001, 10001, 9000, 10001], [0], [10000.0], H=10)
    assert v[0] and y[0] == 0                      # after t+H excluded


def test_irregular_timestamps_use_time_not_rows():
    # dense snapshots early, sparse later: the 10 s window must cover by time
    T = [0, 100, 200, 300, 9_000, 15_000, 30_000]
    ask = [10001, 10001, 10001, 10001, 10001, 9000, 10001]
    y, v, _ = _lab(T, ask, [0, 300], [10000.0, 10000.0], H=10, gap=20)
    assert y[0] == 0 and y[1] == 0                 # 15 000 is outside (0, 10 000] and (300, 10 300]
    y, v, _ = _lab(T, ask, [9_000], [10000.0], H=10, gap=20)
    assert v[0] and y[0] == 1                      # 15 000 is inside (9 000, 19 000]


def test_gap_marks_invalid_not_zero():
    T = [0, 1000, 50_000, 60_000]
    y, v, r = _lab(T, [10001] * 4, [0], [10000.0], H=20, gap=5)
    assert not v[0] and np.isnan(y[0]) and r[0] == 4


def test_gap_spanning_window_end_is_invalid():
    # last obs inside window at 8 s, next at 40 s: the book over (8, 10] is unobserved
    T = [0, 4000, 8000, 40_000]
    y, v, r = _lab(T, [10001] * 4, [0], [10000.0], H=10, gap=5)
    assert not v[0] and r[0] == 4


def test_end_of_dataset_truncation():
    T = [0, 1000, 2000, 3000]
    y, v, r = _lab(T, [10001, 10001, 9000, 10001], [0, 2500], [10000.0, 10000.0], H=10, gap=100)
    assert not v.any() and np.isnan(y).all() and (r == 2).all()


def test_exact_end_observation_is_not_truncated():
    T = [0, 5000, 10000]
    y, v, r = _lab(T, [10001, 10001, 10001], [0], [10000.0], H=10, gap=100)
    assert v[0] and y[0] == 0


def test_period_end_truncation():
    T = list(range(0, 100_000, 1000))
    y, v, r = _lab(T, [10001] * len(T), [50_000, 85_000], [10000.0] * 2, H=10, gap=100, end=90_000)
    assert v[0] and not v[1] and r[1] == 2


def test_missing_prior_book():
    T = [5000, 6000, 20000]
    y, v, r = _lab(T, [10001] * 3, [0], [10000.0], H=10)
    assert not v[0] and r[0] == 1


def test_empty_window():
    T = [0, 30_000, 31_000]
    y, v, r = _lab(T, [10001] * 3, [0], [10000.0], H=10, gap=100)
    assert not v[0] and r[0] == 3


def test_range_min_matches_bruteforce():
    rng = np.random.default_rng(1)
    x = rng.normal(size=500)
    rm = RangeMin(x)
    lo = rng.integers(0, 500, 300)
    hi = np.minimum(lo + rng.integers(0, 80, 300), 499)
    assert np.allclose(rm.query(lo, hi), [x[a:b + 1].min() for a, b in zip(lo, hi)])


def test_bruteforce_equivalence_random():
    rng = np.random.default_rng(3)
    T = np.cumsum(rng.integers(100, 3000, 400)).astype(np.int64)
    ask = 10000 + rng.normal(0, 8, 400)
    t = T[:-50] + rng.integers(0, 50, 350)
    bid = ask[:-50] - 0.1
    y, v, _ = make_labels(T, ask, ask, t, bid, 10, 20, 1000)
    for i in range(len(t)):
        m = (T > t[i]) & (T <= t[i] + 20_000)
        if v[i]:
            assert y[i] == float(ask[m].min() < bid[i] * (1 - 10 / 1e4))
