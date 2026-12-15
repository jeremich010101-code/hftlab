"""Fall/flat dataset, Hyperliquid xyz:SP500, all days in data/cryptohftdata/daily/ (from 2026-04-09).

Decisions on a fixed 5 s grid of the collector receive clock (book cadence changed from ~0.5 s
to ~5.4 s in mid-June, so a grid keeps rows comparable). At decision time T the book is the last
snapshot received <= T; trades, mark/index/funding and OI are those received <= T.
Features: as in make_dataset_xyz.py (book L1-L20, trade windows 10-900 s, basis/funding/OI, time).

Label (rule A), short side, window (T, T+600 s]:
  y_drop     = (bid1_T - lowest ask in window) / bid1_T, bps. The ask path = buyer-aggressor
               trades + grid ask1s + ask1 at T+600, so the low was really buyable.
  y_fall_X   = y_drop > X bps, X in 10/15/20/25
  y_sexit    = (bid1_T - ask1(T+600)) / bid1_T, bps  (time exit when the target is not hit)
  y_tfirst   = seconds to the first touch of each target (for one-position simulation), per X
Long side, same window: y_rise = (highest bid in window - ask1_T) / ask1_T (bid path = seller-
  aggressor trades + grid bid1s + bid1 at T+600), y_rise_X, y_lexit, y_tfirst_rise_X.
  y_gap      = 1 if the book is stale > 60 s at any point in [T, T+600] or the window runs past
               the data -> drop the row.
Rows 5 s apart overlap: split by day.

Usage: python -I experiments/make_dataset_xyz_fall.py
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, '.')
from experiments.make_dataset_xyz import book_features, ctx_features, trade_features
from hft.xyz import LEVELS, asof, load_mark, load_oi, load_trades

SRC = 'data/cryptohftdata/daily'
CACHE = 'results/datasets/xyz_grid_cache'
OUT = 'results/datasets/xyz_SP500_fall600.parquet'
STEP = 5_000
H = 600
THRESH = (10, 15, 20, 25)
STALE = 60_000
US_OPEN, US_CLOSE = 13.5, 20.0


def day_files(kind):
    return [f for f in sorted(glob.glob(f'{SRC}/{kind}/*.parquet')) if os.path.getsize(f) > 2000]


def book_day(path, carry):
    """Top-LEVELS book of one day at the snapshot level, plus the previous day's last snapshot."""
    b = pd.read_parquet(path, columns=['received_time', 'event_time', 'side', 'price', 'quantity',
                                       'order_count'])
    b = b.sort_values('received_time', kind='stable').drop_duplicates(['event_time', 'side', 'price'])
    b['price'] = b.price.astype(float)
    b['quantity'] = b.quantity.astype(float)
    recv = b.groupby('event_time').received_time.min()
    out = {'t_ex': recv.index.to_numpy(np.int64), 't_rx': recv.to_numpy(np.int64) // 10 ** 6}
    for side, asc, k in (('bid', False, 'b'), ('ask', True, 'a')):
        x = b[b.side == side].sort_values(['event_time', 'price'], ascending=[True, asc])
        x['lvl'] = x.groupby('event_time').cumcount()
        x = x[x.lvl < LEVELS]
        for col, name in (('price', 'p'), ('quantity', 'q'), ('order_count', 'n')):
            out[k + name] = (x.pivot(index='event_time', columns='lvl', values=col)
                             .reindex(recv.index, columns=range(LEVELS)).to_numpy(float))
    o = np.argsort(out['t_rx'], kind='stable')
    out = {k: v[o] for k, v in out.items()}
    ok = ~np.isnan(out['bp'][:, 0]) & ~np.isnan(out['ap'][:, 0])
    out = {k: v[ok] for k, v in out.items()}
    if carry is not None:
        out = {k: np.concatenate([carry[k], out[k]]) for k in out}
    return out


def grid_day(day, bk):
    t0 = pd.Timestamp(day).value // 10 ** 6
    T = np.arange(t0 + STEP, t0 + 86_400_000 + 1, STEP)
    k = asof(bk['t_rx'], T)
    T, k = T[k >= 0], k[k >= 0]
    g = {key: v[k] for key, v in bk.items()}
    g['T'] = T
    return g


def build_grid():
    os.makedirs(CACHE, exist_ok=True)
    carry, parts = None, []
    for f in day_files('orderbook'):
        day = os.path.basename(f)[:10]
        cache = f'{CACHE}/{day}.npz'
        if os.path.exists(cache):
            z = dict(np.load(cache))
        else:
            bk = book_day(f, carry)
            z = grid_day(day, bk)
            np.savez(cache, **z)
        carry = {k: z[k][-1:] for k in z if k != 'T'}
        parts.append(z)
        print(day, len(z['T']), flush=True)
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def concat(kind, loader):
    fs = day_files(kind)
    tmp = []
    for f in fs:
        tmp.append(loader(f))
    return pd.concat(tmp, ignore_index=True).sort_values('t_rx', kind='stable').reset_index(drop=True)


def first_touch(path, tb, hit, reached):
    """Seconds (1..H) to the first path value that reaches the target; NaN where not hit."""
    first = np.full(len(tb), np.nan)
    for i in np.flatnonzero(hit):
        j = np.flatnonzero(reached(path[tb[i] + 1: tb[i] + H + 1], i))
        first[i] = j[0] + 1 if len(j) else H
    return first


def labels(g, tr):
    T, bid, ask = g['T'], g['bp'][:, 0], g['ap'][:, 0]
    s0 = int(T[0] // 1000) - 1
    n = int(T[-1] // 1000) - s0 + H + 2
    lo, hi = np.full(n, np.inf), np.full(n, -np.inf)
    t = tr.t_rx.to_numpy() // 1000 - s0
    ok = (t >= 0) & (t < n)
    buy, sell = ok & (tr.sign.to_numpy() > 0), ok & (tr.sign.to_numpy() < 0)
    np.minimum.at(lo, t[buy], tr.price.to_numpy()[buy])        # ask path (short cover)
    np.maximum.at(hi, t[sell], tr.price.to_numpy()[sell])      # bid path (long exit)
    tb = T // 1000 - s0
    np.minimum.at(lo, tb, ask)
    np.maximum.at(hi, tb, bid)
    kend = asof(T, T + H * 1000)
    fmin = np.r_[pd.Series(lo[::-1]).rolling(H, min_periods=1).min().to_numpy()[::-1], np.inf][tb + 1]
    fmax = np.r_[pd.Series(hi[::-1]).rolling(H, min_periods=1).max().to_numpy()[::-1], -np.inf][tb + 1]
    mn, mx = np.fmin(fmin, ask[kend]), np.fmax(fmax, bid[kend])
    f = {'y_drop': (bid - mn) / bid * 1e4, 'y_sexit': (bid - ask[kend]) / bid * 1e4,
         'y_rise': (mx - ask) / ask * 1e4, 'y_lexit': (bid[kend] - ask) / ask * 1e4}
    for X in THRESH:
        f[f'y_fall_{X}'] = (f['y_drop'] > X).astype(np.int8)
        f[f'y_rise_{X}'] = (f['y_rise'] > X).astype(np.int8)
        down, up = bid * (1 - X / 1e4), ask * (1 + X / 1e4)
        f[f'y_tfirst_{X}'] = first_touch(lo, tb, f[f'y_fall_{X}'] == 1, lambda w, i: w <= down[i])
        f[f'y_tfirst_rise_{X}'] = first_touch(hi, tb, f[f'y_rise_{X}'] == 1, lambda w, i: w >= up[i])
    stale = (T - g['t_rx']) > STALE
    c = np.r_[0, np.cumsum(stale)]
    f['y_gap'] = ((c[kend + 1] - c[np.arange(len(T))] > 0) | (T + H * 1000 > T[-1]) |
                  (T[kend] < T + H * 1000 - STALE)).astype(np.int8)
    return pd.DataFrame(f)


def main():
    g = build_grid()
    T = g['T']
    tr = concat('trades', load_trades)
    mk, oi = concat('mark_price', load_mark), concat('open_interest', load_oi)
    print(f'{len(T):,} grid rows, {len(tr):,} trades, {len(mk):,} mark, {len(oi):,} oi', flush=True)
    ts = pd.to_datetime(T, unit='ms')
    hour = ts.hour + ts.minute / 60
    base = pd.DataFrame({'t': T, 'time_utc': ts, 'day': ts.strftime('%Y-%m-%d'),
                         'snap_age': (T - g['t_rx']) / 1000, 'feed_lag': (g['t_rx'] - g['t_ex']) / 1000,
                         'hour_sin': np.sin(2 * np.pi * hour / 24), 'hour_cos': np.cos(2 * np.pi * hour / 24),
                         'weekday': ts.weekday,
                         'us_hours': ((ts.weekday < 5) & (hour >= US_OPEN) & (hour < US_CLOSE)).astype(np.int8)})
    bf = book_features(g)
    df = pd.concat([base, bf, trade_features(tr, T), ctx_features(mk, oi, T, bf.mid.to_numpy()),
                    labels(g, tr)], axis=1).replace([np.inf, -np.inf], np.nan)
    df.to_parquet(OUT, index=False)
    d = df[df.y_gap == 0]
    print(OUT, df.shape, f'{df.day.nunique()} days {df.day.min()}..{df.day.max()}, usable {len(d):,}')
    for side in ('fall', 'rise'):
        for X in THRESH:
            m = d.groupby('day')[f'y_{side}_{X}'].mean() * 100
            print(f'{side}>{X}bps: {d[f"y_{side}_{X}"].mean() * 100:.2f}%  per-day median {m.median():.1f} '
                  f'max {m.max():.1f}  days with 0: {(m == 0).sum()}')
    for X in THRESH:
        print(f'both>{X}bps in same window: {(d[f"y_fall_{X}"] & d[f"y_rise_{X}"]).mean() * 100:.2f}%')


if __name__ == '__main__':
    main()
