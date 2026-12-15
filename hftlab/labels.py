"""Forward-window labels on irregular timestamps.

Definition (short-side opportunity), for decision time t, target distance d (bps), horizon H:
    target_price(t) = b_t * (1 - d / 10_000)
    y_t = 1  iff  min{ a_u : t < u <= t + H } < target_price(t)      (strict '<')
    where a_u ranges over the best ASK of every VALID book snapshot observed with timestamp u.

Validity (no silent zeros):
  * the window (t, t+H] contains at least one valid snapshot;
  * no gap between consecutive valid snapshots that overlaps [t, t+H] is longer than `max_gap_ms`
    (this includes the gap from the last snapshot <= t to the first > t, and the gap spanning t+H);
  * a valid snapshot exists strictly after t+H OR exactly at t+H, so the window is not truncated by
    the end of the data (end-of-dataset truncation -> invalid);
  * the window may not extend past `period_end_ms` (applied by the caller).
Invalid snapshots (crossed, corrupted) are removed from the series beforehand, so they act as gaps.

Rise label (mirror, LONG opportunity: buy at the ask, sell at the bid):
    rise_target_price(t) = a_t * (1 + d / 10_000)
    y_rise_t = 1  iff  max{ b_u : t < u <= t + H } > rise_target_price(t)     (strict '>')
with the same validity rules (same window, same gaps), so fall and rise labels share every exclusion.

Between snapshots the book is unobserved. A label hit means an observed snapshot ask crossed the
target; true intra-snapshot extremes may differ (this is disclosed in reports).
"""
from __future__ import annotations

import numpy as np


def bps_to_frac(bps: float) -> float:
    return bps / 10_000.0


def _round_px(x):
    # remove binary floating-point noise (e.g. 10000 * 1.001 = 10009.999999999998) so that a price exactly on the
    # target level is compared exactly; 1e-9 is far below the 0.1 tick
    return np.round(x, 9)


def target_price(bid: np.ndarray, target_bps: float) -> np.ndarray:
    b = np.asarray(bid, float)
    return _round_px(b - b * bps_to_frac(target_bps))


class RangeMin:
    """Sparse table for O(1) range-min / range-max queries over a static array."""

    def __init__(self, x: np.ndarray, op=np.minimum):
        x = np.asarray(x, float)
        self.op = op
        self.levels = [x]
        k = 1
        while (1 << k) <= len(x):
            prev = self.levels[-1]
            half = 1 << (k - 1)
            self.levels.append(op(prev[:-half], prev[half:]))
            k += 1

    def query(self, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        """Inclusive [lo, hi]; requires lo <= hi elementwise."""
        lo = np.asarray(lo, np.int64)
        hi = np.asarray(hi, np.int64)
        n = hi - lo + 1
        out = np.empty(len(lo), float)
        if len(lo) == 0:
            return out
        k = np.floor(np.log2(np.maximum(n, 1))).astype(np.int64)
        for kk in np.unique(k):
            m = k == kk
            lvl = self.levels[kk]
            out[m] = self.op(lvl[lo[m]], lvl[hi[m] - (1 << kk) + 1])
        return out


def forward_min_ask(snap_t: np.ndarray, snap_ask: np.ndarray, t: np.ndarray, horizon_ms: int,
                    max_gap_ms: float, snap_bid: np.ndarray | None = None) -> dict:
    """Min future ask over (t, t+H] using valid snapshots only, with validity flags.

    snap_t must be sorted ascending (int ms). Returns dict of arrays aligned with t:
      min_ask, valid, reason (0 ok, 1 no prior snapshot, 2 truncated at data end, 3 empty window,
      4 gap too long), and, if snap_bid is given, max_bid (for the forward long-side diagnostic)
      and end_ask (last ask at or before t+H).
    """
    snap_t = np.asarray(snap_t, np.int64)
    t = np.asarray(t, np.int64)
    n = len(snap_t)
    out = {"min_ask": np.full(len(t), np.nan), "valid": np.zeros(len(t), bool),
           "reason": np.zeros(len(t), np.int8), "end_ask": np.full(len(t), np.nan)}
    if snap_bid is not None:
        out["max_bid"] = np.full(len(t), np.nan)
    if n == 0 or len(t) == 0:
        out["reason"][:] = 2
        return out
    j0 = np.searchsorted(snap_t, t, side="right")              # first snapshot strictly after t
    j1 = np.searchsorted(snap_t, t + horizon_ms, side="right") - 1  # last snapshot <= t+H
    reason = np.zeros(len(t), np.int8)
    reason[j0 == 0] = 1                                          # nothing known at/before t
    exact_end = (j1 >= 0) & (j1 < n) & (snap_t[np.clip(j1, 0, n - 1)] == t + horizon_ms)
    truncated = (j1 + 1 >= n) & ~exact_end                       # no observation at/after t+H
    reason[(reason == 0) & truncated] = 2
    reason[(reason == 0) & (j1 < j0)] = 3                        # no observation inside window
    gaps = np.r_[0, np.diff(snap_t)].astype(float)               # gaps[j] = snap_t[j] - snap_t[j-1]
    ok = reason == 0
    if ok.any():
        gmax = RangeMin(gaps, np.maximum)
        hi = np.where(exact_end, j1, j1 + 1)[ok]
        g = gmax.query(j0[ok], hi)
        bad = np.flatnonzero(ok)[g > max_gap_ms]
        reason[bad] = 4
    ok = reason == 0
    if ok.any():
        idx = np.flatnonzero(ok)
        out["min_ask"][idx] = RangeMin(snap_ask, np.minimum).query(j0[idx], j1[idx])
        out["end_ask"][idx] = np.asarray(snap_ask, float)[j1[idx]]
        if snap_bid is not None:
            out["max_bid"][idx] = RangeMin(snap_bid, np.maximum).query(j0[idx], j1[idx])
    out["valid"] = ok
    out["reason"] = reason
    return out


def label_from_min_ask(bid: np.ndarray, min_ask: np.ndarray, valid: np.ndarray, target_bps: float) -> np.ndarray:
    """Float array: 1.0 / 0.0 for valid rows, NaN for invalid rows (never silently 0)."""
    y = (np.asarray(min_ask, float) < target_price(bid, target_bps)).astype(float)
    y[~np.asarray(valid, bool)] = np.nan
    return y


def rise_target_price(ask: np.ndarray, target_bps: float) -> np.ndarray:
    a = np.asarray(ask, float)
    return _round_px(a + a * bps_to_frac(target_bps))


def label_rise_from_max_bid(ask: np.ndarray, max_bid: np.ndarray, valid: np.ndarray, target_bps: float) -> np.ndarray:
    """Float array: 1.0 / 0.0 for valid rows, NaN for invalid rows. Strict '>'."""
    y = (np.asarray(max_bid, float) > rise_target_price(ask, target_bps)).astype(float)
    y[~np.asarray(valid, bool)] = np.nan
    return y


def make_rise_labels(snap_t, snap_bid, snap_ask, t, ask_t, target_bps, horizon_s, max_gap_s, period_end_ms=None):
    """Convenience wrapper used by tests: returns (y, valid, reason)."""
    r = forward_min_ask(snap_t, snap_ask, t, int(horizon_s * 1000), max_gap_s * 1000, snap_bid=snap_bid)
    valid = r["valid"].copy()
    reason = r["reason"].copy()
    if period_end_ms is not None:
        past = (np.asarray(t, np.int64) + int(horizon_s * 1000)) > period_end_ms
        reason[valid & past] = 2
        valid &= ~past
    return label_rise_from_max_bid(ask_t, r["max_bid"], valid, target_bps), valid, reason


def make_labels(snap_t, snap_bid, snap_ask, t, bid_t, target_bps, horizon_s, max_gap_s, period_end_ms=None):
    """Convenience wrapper used by tests: returns (y, valid, reason)."""
    r = forward_min_ask(snap_t, snap_ask, t, int(horizon_s * 1000), max_gap_s * 1000)
    valid = r["valid"].copy()
    reason = r["reason"].copy()
    if period_end_ms is not None:
        past = (np.asarray(t, np.int64) + int(horizon_s * 1000)) > period_end_ms
        reason[valid & past] = 2
        valid &= ~past
    return label_from_min_ask(bid_t, r["min_ask"], valid, target_bps), valid, reason


# ---------------------------------------------------------------- bracket (triple-barrier) labels
# Bracket label (default, `label.kind = "bracket"`): the label IS the trade the backtest takes.
# Short at decision t, reference r = b_t, target distance d, stop multiple k, horizon H:
#     target_px = r (1 - d/1e4)      stop_px = r (1 + k d/1e4)
#     t_tp = first valid snapshot u in (t, t+H] with ask_u <  target_px
#     t_sl = first valid snapshot u in (t, t+H] with ask_u >= stop_px
#     y = 1 iff t_tp exists and (no t_sl or t_tp < t_sl)   -> outcome tp; sl first -> outcome sl; else timeout
# Long mirrors it with r = a_t, bid_u > a_t(1 + d) for the target and bid_u <= a_t(1 - k d) for the stop.
# One snapshot cannot trigger both (target < stop on the same trigger price), so there are no ties.
# k = None (no stop) reduces exactly to the touch label. The window and validity rules are the touch label's.
# Differences from the backtest (disclosed): the label uses the signal-time touch as reference and the best
# price as trigger; the backtest adds entry/exit latency, depth-walked VWAPs and funding.
OUT_TP, OUT_SL, OUT_TIME = 0, 1, 2


def first_hit(levels: list, lo: np.ndarray, hi: np.ndarray, thr: np.ndarray, block_hit) -> np.ndarray:
    """Smallest j in [lo, hi] whose value hits `thr`, or -1. `levels` is a RangeMin sparse table (min for
    '<' / '<=' hits, max for '>' / '>=' hits); block_hit(extreme, thr) says whether a block contains a hit.
    Binary lifting: skip the largest hit-free power-of-two blocks, O(log n) vectorised steps."""
    lo = np.asarray(lo, np.int64)
    hi = np.asarray(hi, np.int64)
    thr = np.asarray(thr, float)
    n = len(levels[0])
    pos = lo.copy()
    for k in range(len(levels) - 1, -1, -1):
        size = 1 << k
        lvl = levels[k]
        can = pos + size - 1 <= hi
        if not can.any():
            continue
        v = lvl[np.where(can, pos, 0)]
        with np.errstate(invalid="ignore"):
            free = can & ~block_hit(v, thr)
        pos = np.where(free, pos + size, pos)
    with np.errstate(invalid="ignore"):
        found = (pos <= hi) & (pos < n) & block_hit(levels[0][np.clip(pos, 0, n - 1)], thr)
    return np.where(found, pos, -1)


class BracketBook:
    """Sparse tables over one stretch of valid top-of-book snapshots (sorted by time)."""

    def __init__(self, snap_t, bid, ask):
        self.t = np.asarray(snap_t, np.int64)
        self.bid = np.asarray(bid, float)
        self.ask = np.asarray(ask, float)
        self.ask_min = RangeMin(self.ask, np.minimum).levels
        self.ask_max = RangeMin(self.ask, np.maximum).levels
        self.bid_min = RangeMin(self.bid, np.minimum).levels
        self.bid_max = RangeMin(self.bid, np.maximum).levels


def bracket_outcome(book: BracketBook, t: np.ndarray, ref: np.ndarray, horizon_ms: int, target_bps: float,
                    stop_mult: float | None, side: int) -> dict:
    """Per decision: outcome (0 tp, 1 sl, 2 timeout, -1 empty window), exit price, gross bps vs `ref`.
    side -1 = short (ref = bid_t, trigger = ask), +1 = long (ref = ask_t, trigger = bid).
    Validity is NOT checked here: callers mask with the touch-label validity."""
    t = np.asarray(t, np.int64)
    ref = np.asarray(ref, float)
    j0 = np.searchsorted(book.t, t, side="right")
    j1 = np.searchsorted(book.t, t + horizon_ms, side="right") - 1
    d = bps_to_frac(target_bps)
    if side < 0:
        tpx = _round_px(ref - ref * d)
        i_tp = first_hit(book.ask_min, j0, j1, tpx, lambda v, th: v < th)
        if stop_mult is None:
            i_sl = np.full(len(t), -1)
        else:
            spx = _round_px(ref + ref * d * stop_mult)
            i_sl = first_hit(book.ask_max, j0, j1, spx, lambda v, th: v >= th)
        px = book.ask
    else:
        tpx = _round_px(ref + ref * d)
        i_tp = first_hit(book.bid_max, j0, j1, tpx, lambda v, th: v > th)
        if stop_mult is None:
            i_sl = np.full(len(t), -1)
        else:
            spx = _round_px(ref - ref * d * stop_mult)
            i_sl = first_hit(book.bid_min, j0, j1, spx, lambda v, th: v <= th)
        px = book.bid
    tp = (i_tp >= 0) & ((i_sl < 0) | (i_tp < i_sl))
    sl = (i_sl >= 0) & ~tp
    out = np.where(tp, OUT_TP, np.where(sl, OUT_SL, OUT_TIME)).astype(np.int8)
    empty = j1 < j0
    out[empty] = -1
    i_x = np.where(tp, i_tp, np.where(sl, i_sl, j1))
    exit_px = np.where(empty, np.nan, px[np.clip(i_x, 0, len(px) - 1)])
    with np.errstate(invalid="ignore", divide="ignore"):
        gross = (exit_px / ref - 1) * 1e4 * side
    return {"outcome": out, "exit_px": exit_px, "gross_bps": gross, "i_exit": i_x}
