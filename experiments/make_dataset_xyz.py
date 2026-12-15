"""Unified dataset: Hyperliquid xyz:SP500 perp, 2026-10-03..11-03, from data/cryptohftdata/.

One row per order-book snapshot (~every 5.4 s, ~508k rows). Decision time T = the snapshot's
receive time (t_rx, collector clock in ms). Every feature uses only rows received at or before T:
trades (t_rx <= T), mark/index/funding and open interest (t_rx <= T). All clocks are the same
collector clock, so the join has no look-ahead.

Features
  book      spread, micro-price offset, size imbalance over the top 1/3/5/10/20 levels,
            log depth ratio, order counts at L1, distance to level 5/20, Cont OFI vs the
            previous snapshot, mid change since the previous snapshot
  trades    over the last 10/30/60/300/900 s: return, trade-flow imbalance, log volume,
            log trade count, realised vol (trade-to-trade), distance from window high/low
  mark      basis mid vs oracle index (bps), mark vs mid, funding rate, funding change 1 h
  oi        log OI, OI change over 5/15/60 min (%)
  time      hour-of-day sin/cos, weekday, US cash-hours flag
  data      age of the snapshot (rx - ex), gap to the previous snapshot

Labels (all prefixed y_, e.g. y_drop_60), window (T, T+H] for H in HORIZONS (s), before fees:
  ret_H        mid(T+H) / mid(T) - 1, bps (mid from the last snapshot received <= T+H)
  drop_H       (bid1_T - lowest ask in window) / bid1_T, bps     best short exit
  rise_H       (highest bid in window - ask1_T) / ask1_T, bps    best long exit
  sexit_H      (bid1_T - ask1(T+H)) / bid1_T, bps                short, time exit at T+H
  lexit_H      (bid1(T+H) - ask1_T) / ask1_T, bps                long, time exit at T+H
  The window's ask path = buyer-aggressor trade prices and snapshot ask1s, bid path = seller-
  aggressor trades and snapshot bid1s, so every extreme was really tradable. Resolution is 1 s:
  trades in the rest of second floor(T) are left out (conservative).
  y_gap_H = 1 if the window holds a book gap > 60 s or runs past the data; drop those rows when
  training on H.
Classification labels (e.g. y_drop_H > cost) are left to the experiment since the
fee level is a choice. Rows overlap in time: split train/test by day, never by row.

Usage: python -I experiments/make_dataset_xyz.py [data/cryptohftdata]
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, '.')
from hft.xyz import asof, load_book, load_mark, load_oi, load_trades

TAG = 'XYZ_SP500_2026-10-03_2026-11-03'
HORIZONS = (10, 30, 60, 300, 900, 3600)
WINDOWS = (10, 30, 60, 300, 900)
GAP_S = 60
OUT = 'results/datasets'
US_OPEN, US_CLOSE = 13.5, 20.0          # UTC hours; EST from 2026-11-02 shifts this by 1 h


def book_features(bk):
    bp, bq, ap, aq = bk['bp'], bk['bq'], bk['ap'], bk['aq']
    mid = (bp[:, 0] + ap[:, 0]) / 2
    f = {'mid': mid, 'bid1': bp[:, 0], 'ask1': ap[:, 0],
         'spread_bps': (ap[:, 0] - bp[:, 0]) / mid * 1e4}
    micro = (bp[:, 0] * aq[:, 0] + ap[:, 0] * bq[:, 0]) / (bq[:, 0] + aq[:, 0])
    f['micro_bps'] = (micro - mid) / mid * 1e4
    for L in (1, 3, 5, 10, 20):
        b, a = np.nansum(bq[:, :L], 1), np.nansum(aq[:, :L], 1)
        f[f'obi_{L}'] = (b - a) / (b + a)
        if L >= 5:
            f[f'ldr_{L}'] = np.log1p(b) - np.log1p(a)
    f['bn1'], f['an1'] = bk['bn'][:, 0], bk['an'][:, 0]
    for L in (5, 20):
        f[f'bdist_{L}'] = (mid - bp[:, L - 1]) / mid * 1e4
        f[f'adist_{L}'] = (ap[:, L - 1] - mid) / mid * 1e4
    # Cont OFI at L1 vs the previous snapshot (sizes in contracts)
    pb, pa = np.r_[np.nan, bp[:-1, 0]], np.r_[np.nan, ap[:-1, 0]]
    qb, qa = np.r_[np.nan, bq[:-1, 0]], np.r_[np.nan, aq[:-1, 0]]
    e_b = np.where(bp[:, 0] >= pb, bq[:, 0], 0) - np.where(bp[:, 0] <= pb, qb, 0)
    e_a = np.where(ap[:, 0] <= pa, aq[:, 0], 0) - np.where(ap[:, 0] >= pa, qa, 0)
    f['ofi1'] = e_b - e_a
    f['dmid_bps'] = (mid / np.r_[np.nan, mid[:-1]] - 1) * 1e4
    return pd.DataFrame(f)


def trade_features(tr, T):
    t = tr.t_rx.to_numpy()
    px, q, s = tr.price.to_numpy(), tr.qty.to_numpy(), tr.sign.to_numpy()
    c_q, c_sq = np.r_[0, np.cumsum(q)], np.r_[0, np.cumsum(s * q)]
    lr = np.r_[0, np.diff(np.log(px))] * 1e4
    c_r2 = np.r_[0, np.cumsum(lr ** 2)]
    j = np.searchsorted(t, T, side='right')            # trades [0, j) are known at T
    last = px[np.clip(j - 1, 0, None)]
    f = {'last_px': last}
    ps = pd.Series(px, index=pd.to_datetime(t, unit='ms'))
    for W in WINDOWS:
        i = np.searchsorted(t, T - W * 1000, side='right')
        v = c_q[j] - c_q[i]
        f[f'tfi_{W}'] = np.where(v > 0, (c_sq[j] - c_sq[i]) / np.where(v > 0, v, 1), 0)
        f[f'lvol_{W}'] = np.log1p(v)
        f[f'ntr_{W}'] = np.log1p(j - i)
        f[f'rv_{W}'] = np.sqrt(c_r2[j] - c_r2[np.minimum(i + 1, j)])
        prev = px[np.clip(i - 1, 0, None)]             # last price before the window
        f[f'ret_{W}'] = (last / prev - 1) * 1e4
        hi = ps.rolling(f'{W}s').max().to_numpy()[np.clip(j - 1, 0, None)]
        lo = ps.rolling(f'{W}s').min().to_numpy()[np.clip(j - 1, 0, None)]
        f[f'dhi_{W}'] = (last / np.fmax(hi, last) - 1) * 1e4   # window may have no trades
        f[f'dlo_{W}'] = (last / np.fmin(lo, last) - 1) * 1e4
    return pd.DataFrame(f)


def asof_cols(src, T, cols):
    k = asof(src.t_rx.to_numpy(), T)
    out = {c: np.where(k >= 0, src[c].to_numpy()[np.clip(k, 0, None)], np.nan) for c in cols}
    out['age'] = np.where(k >= 0, T - src.t_rx.to_numpy()[np.clip(k, 0, None)], np.nan) / 1000
    return out


def ctx_features(mk, oi, T, mid):
    m = asof_cols(mk, T, ['mark', 'index', 'funding'])
    f = {'basis_bps': (mid / m['index'] - 1) * 1e4, 'mark_bps': (m['mark'] / mid - 1) * 1e4,
         'funding': m['funding'] * 1e4, 'mark_age': m['age']}
    f['dfund_3600'] = f['funding'] - asof_cols(mk, T - 3600_000, ['funding'])['funding'] * 1e4
    o = asof_cols(oi, T, ['oi'])
    f['loi'] = np.log(o['oi'])
    for W in (300, 900, 3600):
        f[f'doi_{W}'] = (o['oi'] / asof_cols(oi, T - W * 1000, ['oi'])['oi'] - 1) * 100
    return pd.DataFrame(f)


def labels(bk, tr, T, gaps):
    """Forward extremes on a 1 s grid of the collector clock."""
    s0 = int(T[0] // 1000) - 1
    n = int(T[-1] // 1000) - s0 + max(HORIZONS) + 2
    lo_ask, hi_bid = np.full(n, np.inf), np.full(n, -np.inf)
    t = tr.t_rx.to_numpy() // 1000 - s0
    ok = (t >= 0) & (t < n)
    buy, sell = ok & (tr.sign.to_numpy() > 0), ok & (tr.sign.to_numpy() < 0)
    np.minimum.at(lo_ask, t[buy], tr.price.to_numpy()[buy])
    np.maximum.at(hi_bid, t[sell], tr.price.to_numpy()[sell])
    tb = T // 1000 - s0
    np.minimum.at(lo_ask, tb, bk['ap'][:, 0])
    np.maximum.at(hi_bid, tb, bk['bp'][:, 0])
    bid, ask, mid = bk['bp'][:, 0], bk['ap'][:, 0], (bk['bp'][:, 0] + bk['ap'][:, 0]) / 2
    gap_end = T[1:][gaps[1:] > GAP_S * 1000]           # snapshots that close a long gap
    f = {}
    for H in HORIZONS:
        # min over seconds [tb+1, tb+H]
        fmin = pd.Series(lo_ask[::-1]).rolling(H, min_periods=1).min().to_numpy()[::-1]
        fmax = pd.Series(hi_bid[::-1]).rolling(H, min_periods=1).max().to_numpy()[::-1]
        mn, mx = fmin[tb + 1], fmax[tb + 1]
        k = asof(T, T + H * 1000)
        f[f'y_ret_{H}'] = (mid[k] / mid - 1) * 1e4
        f[f'y_drop_{H}'] = (bid - np.fmin(mn, ask[k])) / bid * 1e4
        f[f'y_rise_{H}'] = (np.fmax(mx, bid[k]) - ask) / ask * 1e4
        f[f'y_sexit_{H}'] = (bid - ask[k]) / bid * 1e4
        f[f'y_lexit_{H}'] = (bid[k] - ask) / ask * 1e4
        g = np.searchsorted(gap_end, T, side='right') < np.searchsorted(gap_end, T + H * 1000, side='right')
        f[f'y_gap_{H}'] = (g | (T + H * 1000 > T[-1])).astype(np.int8)
    return pd.DataFrame(f)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else 'data/cryptohftdata'
    p = lambda k: os.path.join(src, f'{k}_{TAG}.parquet')
    bk = load_book(p('orderbook'))
    tr = load_trades(p('trades'))
    mk, oi = load_mark(p('mark_price')), load_oi(p('open_interest'))
    order = np.argsort(bk['t_rx'], kind='stable')
    bk = {k: v[order] for k, v in bk.items()}
    T = bk['t_rx']
    print(f'{len(T):,} snapshots, {len(tr):,} trades, {len(mk):,} mark, {len(oi):,} oi')

    gaps = np.r_[0, np.diff(T)]
    ts = pd.to_datetime(T, unit='ms')
    hour = ts.hour + ts.minute / 60
    base = pd.DataFrame({'t_rx': T, 't_ex': bk['t_ex'], 'time_utc': ts, 'day': ts.strftime('%Y-%m-%d'),
                         'snap_age': (T - bk['t_ex']) / 1000, 'snap_gap': gaps / 1000,
                         'hour_sin': np.sin(2 * np.pi * hour / 24), 'hour_cos': np.cos(2 * np.pi * hour / 24),
                         'weekday': ts.weekday,
                         'us_hours': ((ts.weekday < 5) & (hour >= US_OPEN) & (hour < US_CLOSE)).astype(np.int8)})
    bf = book_features(bk)
    df = pd.concat([base, bf, trade_features(tr, T), ctx_features(mk, oi, T, bf.mid.to_numpy()),
                    labels(bk, tr, T, gaps)], axis=1)
    df = df.replace([np.inf, -np.inf], np.nan)

    os.makedirs(OUT, exist_ok=True)
    path = f'{OUT}/xyz_SP500_unified.parquet'
    df.to_parquet(path, index=False)
    print(path, df.shape, f'{df.day.nunique()} days {df.day.min()}..{df.day.max()}')
    feat = [c for c in df.columns if not c.startswith('y_')]
    na = df[feat].isna().mean()
    print('features with NaN:', (na[na > 0] * 100).round(3).to_dict())
    for H in HORIZONS:
        d = df[df[f'y_gap_{H}'] == 0]
        print(f'H={H:>4}s rows {len(d):,}  ret sd {d[f"y_ret_{H}"].std():.2f}  drop p50/p90 '
              f'{d[f"y_drop_{H}"].median():.1f}/{d[f"y_drop_{H}"].quantile(.9):.1f}  rise p50/p90 '
              f'{d[f"y_rise_{H}"].median():.1f}/{d[f"y_rise_{H}"].quantile(.9):.1f}  sexit/lexit mean '
              f'{d[f"y_sexit_{H}"].mean():.2f}/{d[f"y_lexit_{H}"].mean():.2f}  '
              f'drop>8 {(d[f"y_drop_{H}"] > 8).mean() * 100:.1f}%  rise>8 {(d[f"y_rise_{H}"] > 8).mean() * 100:.1f}%')


if __name__ == '__main__':
    main()
