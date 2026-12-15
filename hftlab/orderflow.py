"""Order-flow primitives built from the trade stream: footprint, volume profile (POC / value area / HVN / LVN)
and cumulative delta (CVD) with price/CVD divergence.

Definitions (all volumes in contracts, aggressor side from the trade feed: sign +1 = buyer lifted the ask,
-1 = seller hit the bid)
  footprint      per bar and price bin: bid volume (sell-aggressor) and ask volume (buy-aggressor); delta = ask - bid.
  diagonal imbalance  buy imbalance at bin p: ask_vol[p] >= ratio * bid_vol[p-1] (and ask_vol[p] > 0);
                 sell imbalance at bin p: bid_vol[p] >= ratio * ask_vol[p+1] (and bid_vol[p] > 0). A "stack" is a run
                 of consecutive imbalanced bins (3+ is the usual signal).
  POC            bin with the most volume (ties -> lowest price bin).
  value area     start at the POC and repeatedly add the neighbouring bin (above or below) with the larger volume
                 until >= va_frac (70 %) of the volume is inside; VAH / VAL = top / bottom bin of that range.
  HVN / LVN      on the profile smoothed with a [1, 2, 1] / 4 kernel: HVN = local maximum >= hvn_k x mean bin volume
                 (mean over the bins between the lowest and highest traded bin); LVN = local minimum <= lvn_k x mean,
                 strictly inside the traded range.
  CVD            running sum of signed trade volume; session CVD resets at 00:00 UTC.
  divergence     over a window w: price makes a new high (mid >= every mid in the window) while CVD is below its
                 window high -> bearish divergence, strength = (max CVD - CVD) / window volume. Bullish mirrors it at
                 new lows. Divergence is a warning, not an entry (it is fed to the model as a feature, never traded alone).

Price bins for features are log-spaced: bin(p) = floor(ln(p) * 1e4 / bin_bps), so one bin is bin_bps basis points at
any price level. The chart (footprint.py) uses absolute tick-multiple bins instead.

Every scan is causal: the window for decision time T is (T_start, T] over trades sorted by time, nothing after T.
"""
from __future__ import annotations

import numpy as np
from numba import njit

PROFILE_COLS = ("poc_dist_bps", "vah_dist_bps", "val_dist_bps", "va_width_bps", "va_pos", "hvn_up_bps", "hvn_dn_bps",
                "lvn_up_bps", "lvn_dn_bps", "vol_at_px", "vol_skew")
FOOTPRINT_COLS = ("stack_buy", "stack_sell", "imb_net", "poc_pos", "hi_delta", "lo_delta", "hi_vol_frac", "lo_vol_frac")


def log_bins(price: np.ndarray, bin_bps: float) -> np.ndarray:
    return np.floor(np.log(price) * 1e4 / bin_bps).astype(np.int64)


def ref_pos(price: np.ndarray, bin_bps: float, b0: int) -> np.ndarray:
    """Continuous position of a price in bin units relative to bin b0, with bin centres at integers."""
    return np.log(price) * 1e4 / bin_bps - b0 - 0.5


@njit(cache=True)
def _value_area(h, lo, hi, poc, frac):
    tot = 0.0
    for j in range(lo, hi + 1):
        tot += h[j]
    a, b = poc, poc
    acc = h[poc]
    while acc < frac * tot and (a > lo or b < hi):
        up = h[b + 1] if b < hi else -1.0
        dn = h[a - 1] if a > lo else -1.0
        if up >= dn:
            b += 1
            acc += up
        else:
            a -= 1
            acc += dn
    return a, b, tot


@njit(cache=True)
def profile_stats(h, lo, hi, x, va_frac, hvn_k, lvn_k, out):
    """Stats of histogram h over bins [lo, hi] relative to reference position x (bin units). Writes PROFILE_COLS
    (distances in bins; the caller converts to bps)."""
    poc = lo
    for j in range(lo, hi + 1):
        if h[j] > h[poc]:
            poc = j
    a, b, tot = _value_area(h, lo, hi, poc, va_frac)
    out[0] = poc - x
    out[1] = b + 0.5 - x
    out[2] = a - 0.5 - x
    out[3] = b - a + 1.0
    out[4] = (x - (a - 0.5)) / (b - a + 1.0)
    nb = hi - lo + 1
    mean = tot / nb
    sm = np.empty(nb)
    for j in range(lo, hi + 1):
        sm[j - lo] = (2.0 * h[j] + (h[j - 1] if j > lo else 0.0) + (h[j + 1] if j < hi else 0.0)) / 4.0
    hu, hd, lu, ld = np.nan, np.nan, np.nan, np.nan
    xr = int(np.floor(x + 0.5))
    smax, sm_x, above = 0.0, 0.0, 0.0
    for i in range(nb):
        j = lo + i
        sj = sm[i]
        smax = max(smax, sj)
        if j == xr:
            sm_x = sj
        if j > xr:
            above += h[j]
        elif j < xr:
            above -= h[j]
        d = j - x
        left = sm[i - 1] if i > 0 else -1.0
        right = sm[i + 1] if i < nb - 1 else -1.0
        if sj >= hvn_k * mean and sj >= left and sj > right:          # local max (rightmost bin of a plateau)
            if d >= 0:
                if np.isnan(hu) or d < hu:
                    hu = d
            elif np.isnan(hd) or -d < hd:
                hd = -d
        if 0 < i < nb - 1 and sj <= lvn_k * mean and sj <= left and sj < right:   # interior local min
            if d >= 0:
                if np.isnan(lu) or d < lu:
                    lu = d
            elif np.isnan(ld) or -d < ld:
                ld = -d
    out[5], out[6], out[7], out[8] = hu, hd, lu, ld
    out[9] = sm_x / smax if smax > 0 else 0.0
    out[10] = above / tot if tot > 0 else 0.0


@njit(cache=True)
def profile_scan(tt, tb, tq, nb, T, Ts, X, va_frac, hvn_k, lvn_k):
    """Rolling volume profile. Trades (time tt sorted, bin tb in [0, nb), qty tq). For each i the window is trades
    with Ts[i] < tt <= T[i]; T and Ts must be non-decreasing. X[i] = reference position (bin units).
    Returns (len(T), len(PROFILE_COLS)) with NaN rows where the window has no trades."""
    m = len(T)
    out = np.full((m, 11), np.nan)
    h = np.zeros(nb)
    cnt = np.zeros(nb, np.int64)
    n = len(tt)
    lo_i, hi_i = 0, 0
    bmin, bmax = nb, -1
    row = np.empty(11)
    for i in range(m):
        while hi_i < n and tt[hi_i] <= T[i]:
            b = tb[hi_i]
            h[b] += tq[hi_i]
            cnt[b] += 1
            if b < bmin:
                bmin = b
            if b > bmax:
                bmax = b
            hi_i += 1
        while lo_i < hi_i and tt[lo_i] <= Ts[i]:
            b = tb[lo_i]
            h[b] -= tq[lo_i]
            cnt[b] -= 1
            if cnt[b] == 0:
                h[b] = 0.0
            lo_i += 1
        if lo_i >= hi_i:
            bmin, bmax = nb, -1
            continue
        while cnt[bmin] == 0:
            bmin += 1
        while cnt[bmax] == 0:
            bmax -= 1
        profile_stats(h, bmin, bmax, X[i], va_frac, hvn_k, lvn_k, row)
        out[i, :] = row
    return out


@njit(cache=True)
def footprint_scan(tt, tb, tq, ts, nb, T, Ts, ratio):
    """Rolling footprint over (Ts[i], T[i]] with diagonal imbalance ratio `ratio`. Returns FOOTPRINT_COLS."""
    m = len(T)
    out = np.full((m, 8), np.nan)
    buy = np.zeros(nb)
    sell = np.zeros(nb)
    cnt = np.zeros(nb, np.int64)
    n = len(tt)
    lo_i, hi_i = 0, 0
    bmin, bmax = nb, -1
    for i in range(m):
        while hi_i < n and tt[hi_i] <= T[i]:
            b = tb[hi_i]
            if ts[hi_i] > 0:
                buy[b] += tq[hi_i]
            else:
                sell[b] += tq[hi_i]
            cnt[b] += 1
            if b < bmin:
                bmin = b
            if b > bmax:
                bmax = b
            hi_i += 1
        while lo_i < hi_i and tt[lo_i] <= Ts[i]:
            b = tb[lo_i]
            if ts[lo_i] > 0:
                buy[b] -= tq[lo_i]
            else:
                sell[b] -= tq[lo_i]
            cnt[b] -= 1
            if cnt[b] == 0:
                buy[b] = 0.0
                sell[b] = 0.0
            lo_i += 1
        if lo_i >= hi_i:
            bmin, bmax = nb, -1
            continue
        while cnt[bmin] == 0:
            bmin += 1
        while cnt[bmax] == 0:
            bmax -= 1
        out[i, :] = footprint_stats(buy, sell, bmin, bmax, ratio)
    return out


@njit(cache=True)
def footprint_stats(buy, sell, lo, hi, ratio):
    o = np.zeros(8)
    tot = 0.0
    poc = lo
    for j in range(lo, hi + 1):
        v = buy[j] + sell[j]
        tot += v
        if v > buy[poc] + sell[poc]:
            poc = j
    run_b = run_s = best_b = best_s = nb_ = ns_ = 0
    for j in range(lo, hi + 1):
        ib = j > lo and buy[j] > 0 and buy[j] >= ratio * sell[j - 1]
        is_ = j < hi and sell[j] > 0 and sell[j] >= ratio * buy[j + 1]
        run_b = run_b + 1 if ib else 0
        run_s = run_s + 1 if is_ else 0
        nb_ += ib
        ns_ += is_
        best_b = max(best_b, run_b)
        best_s = max(best_s, run_s)
    o[0], o[1] = best_b, best_s
    o[2] = (nb_ - ns_) / (hi - lo + 1)
    o[3] = (poc - lo) / (hi - lo) if hi > lo else 0.5
    if tot > 0:
        o[4] = (buy[hi] - sell[hi]) / tot
        o[5] = (buy[lo] - sell[lo]) / tot
        o[6] = (buy[hi] + sell[hi]) / tot
        o[7] = (buy[lo] + sell[lo]) / tot
    return o


def rolling_max_min(x: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Causal rolling max / min over the last n points (including the current one), NaN-aware."""
    import pandas as pd
    s = pd.Series(x)
    r = s.rolling(n, min_periods=1)
    return r.max().to_numpy(), r.min().to_numpy()


def divergence(mid: np.ndarray, cvd: np.ndarray, vol_w: np.ndarray, n: int) -> dict:
    """Price/CVD divergence on a regular grid over the last n points (see module doc). Returns
    pos_gap = price position in its window range minus CVD position in its range (both in [0, 1]);
    bear / bull = divergence strength at new highs / lows (0 when there is none)."""
    pmax, pmin = rolling_max_min(mid, n)
    cmax, cmin = rolling_max_min(cvd, n)
    with np.errstate(invalid="ignore", divide="ignore"):
        pp = np.where(pmax > pmin, (mid - pmin) / (pmax - pmin), 0.5)
        cp = np.where(cmax > cmin, (cvd - cmin) / (cmax - cmin), 0.5)
        v = np.maximum(vol_w, 1e-12)
        bear = np.where((mid >= pmax) & (pmax > pmin), (cmax - cvd) / v, 0.0)
        bull = np.where((mid <= pmin) & (pmax > pmin), (cvd - cmin) / v, 0.0)
    bad = ~np.isfinite(mid)
    for a in (pp, cp, bear, bull):
        a[bad] = np.nan
    return {"pos_gap": pp - cp, "bear": bear, "bull": bull}
