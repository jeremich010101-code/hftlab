"""Binance USD-M TradFi perps (SPYUSDT / QQQUSDT) from the free public archive.

The archive has trades (aggTrades) and coarse depth (bookDepth: cumulative size within
+-0.2/1/2/3/4/5 % of price every 30 s), but no best bid/ask. The grid therefore uses synthetic
quotes: mid = last trade price, bid1/ask1 = mid -/+ half the calibrated spread (1 tick, see
experiments/calibrate_spread.py). Per-second extremes come from trade prices.

Only US cash hours on NYSE trading days are used (13:30-20:00 UTC; all data is in EDT), since the
contract's price index is frozen when the underlying market is closed.
"""
import glob
import os

import numpy as np
import pandas as pd

TICK = 0.01
US_OPEN, US_CLOSE = 13 * 3600 + 30 * 60, 20 * 3600
NYSE_HOLIDAYS_2026 = {'2026-05-25', '2026-06-19', '2026-07-03', '2026-09-07'}
DEPTH_LEVELS = (0.2, 1.0, 2.0)


def trading_days(root, symbol):
    files = sorted(glob.glob(os.path.join(root, 'binance', 'aggTrades', symbol, '*.zip')))
    days = [os.path.basename(f)[-14:-4] for f in files]
    depth = os.path.join(root, 'binance', 'bookDepth', symbol, f'{symbol}-bookDepth-%s.zip')
    return [d for d in days if pd.Timestamp(d).weekday() < 5 and d not in NYSE_HOLIDAYS_2026
            and os.path.exists(depth % d)]          # the archive misses a few files


def _read_trades(root, symbol, day, start=US_OPEN, end=US_CLOSE):
    f = os.path.join(root, 'binance', 'aggTrades', symbol, f'{symbol}-aggTrades-{day}.zip')
    t = pd.read_csv(f, usecols=['price', 'quantity', 'transact_time', 'is_buyer_maker'])
    t['s'] = (t.transact_time // 1000 - pd.Timestamp(day).value // 10 ** 9).astype(int)
    t = t[(t.s >= start) & (t.s < end)]
    t['sign'] = np.where(t.is_buyer_maker.astype(str).str.lower() == 'true', -1, 1)   # buyer maker = sell aggressor
    return t


def _read_depth(root, symbol, day):
    f = os.path.join(root, 'binance', 'bookDepth', symbol, f'{symbol}-bookDepth-{day}.zip')
    d = pd.read_csv(f)
    d['s'] = ((pd.to_datetime(d.timestamp) - pd.Timestamp(day)).dt.total_seconds()).astype(int)
    p = d.pivot_table(index='s', columns='percentage', values='depth', aggfunc='last')
    out = pd.DataFrame(index=p.index)
    for L in DEPTH_LEVELS:
        b, a = p.get(-L), p.get(L)
        out[f'dimb_{L}'] = (b - a) / (b + a)          # >0 = more resting bids near price
        out[f'dlog_{L}'] = np.log((b + 1) / (a + 1))
    return out


def build_day(root, symbol, day, spread_ticks=1.0, start=US_OPEN, end=US_CLOSE):
    """Per-second grid over [start, end) seconds of the UTC day (default US cash hours)."""
    t = _read_trades(root, symbol, day, start, end)
    secs = np.arange(start, end)
    g = pd.DataFrame({'sec': secs})
    agg = t.groupby('s').agg(last=('price', 'last'), lo=('price', 'min'), hi=('price', 'max'),
                             volume=('quantity', 'sum'), n_trades=('price', 'size'))
    agg['signed_vol'] = (t.sign * t.quantity).groupby(t.s).sum()
    agg = agg.reindex(secs)
    last = agg['last'].ffill().bfill()
    half = spread_ticks * TICK / 2
    g['mid'] = last.to_numpy()
    g['bid1'] = g.mid - half
    g['ask1'] = g.mid + half
    lo = agg.lo.fillna(last).to_numpy()
    hi = agg.hi.fillna(last).to_numpy()
    prev = np.r_[g.mid.iloc[0], g.mid.to_numpy()[:-1]]
    g['min_ask'] = np.fmin(prev, lo) + half           # ask touched at least as low as the lowest trade
    g['max_bid'] = np.fmax(prev, hi) - half
    g['volume'] = agg.volume.fillna(0).to_numpy()
    g['signed_vol'] = agg.signed_vol.fillna(0).to_numpy()
    g['n_ticks'] = agg.n_trades.fillna(0).to_numpy()
    # depth snapshot known at second t = last snapshot with timestamp <= t (30 s cadence)
    dep = _read_depth(root, symbol, day)
    dep = dep[~dep.index.duplicated(keep='last')].sort_index()
    pos = np.searchsorted(dep.index.to_numpy(), secs, side='right') - 1
    for c in dep.columns:
        v = dep[c].to_numpy()[np.clip(pos, 0, None)]
        g[c] = np.where(pos >= 0, v, np.nan)
    g['day'] = day
    return g


def features(g):
    """Trade-based short-horizon features + 30 s depth imbalance + long rise ratios.
    All use data up to the end of second t only."""
    f = {}
    mid, vol, sv = g.mid, g.volume, g.signed_vol
    for L in (10, 30, 60, 120, 300, 600, 1200):
        f[f'ret_{L}'] = (mid / mid.shift(L).fillna(mid.iloc[0]) - 1) * 1e4
    for L in (10, 30, 60, 300, 900):
        v = vol.rolling(L, min_periods=1).sum()
        f[f'tfi_{L}'] = sv.rolling(L, min_periods=1).sum() / v.replace(0, np.nan)
        f[f'lvol_{L}'] = np.log1p(v)
    r1 = (mid.diff().fillna(0) / mid) * 1e4
    for L in (60, 300, 900):
        f[f'rv_{L}'] = np.sqrt((r1 ** 2).rolling(L, min_periods=1).sum())
        f[f'ntr_{L}'] = np.log1p(g.n_ticks.rolling(L, min_periods=1).sum())
    for L in (300, 1200):
        f[f'dhi_{L}'] = (mid / mid.rolling(L, min_periods=1).max() - 1) * 1e4
        f[f'dlo_{L}'] = (mid / mid.rolling(L, min_periods=1).min() - 1) * 1e4
    for L in DEPTH_LEVELS:
        f[f'dimb_{L}'] = g[f'dimb_{L}']
        f[f'dimb_{L}_ch300'] = g[f'dimb_{L}'] - g[f'dimb_{L}'].shift(300)
    f['tod'] = (g.sec - US_OPEN) / 3600.0
    return pd.DataFrame(f).replace([np.inf, -np.inf], np.nan).fillna(0)
