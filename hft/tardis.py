"""Tardis free-tier Binance-futures days (book_snapshot_25) -> 1-second grid with real L1-L3 book.

Same grid convention as hft/data.py: row = book state at the END of second s; min_ask / max_bid are
the per-second extremes (including the state carried in from the previous second). Columns match
hft/data.build_grid (bid1..3, ask1..3, bq1..3, aq1..3, mid, min_ask, max_bid, ofi, n_ticks) so
hft/features.original_features and short_features work unchanged. US cash hours only.
"""
import os

import numpy as np
import pandas as pd

from .binance import US_CLOSE, US_OPEN
from .data import ofi_ticks


def build_day(root, symbol, day):
    f = os.path.join(root, 'tardis', 'book_snapshot_25', symbol, f'{symbol}_{day}.csv.gz')
    cols = ['timestamp'] + [f'{s}[{i}].{k}' for s in ('bids', 'asks') for i in range(3) for k in ('price', 'amount')]
    b = pd.read_csv(f, usecols=cols)
    t = b.timestamp.to_numpy() / 1e6 - pd.Timestamp(day).value / 1e9
    q = pd.DataFrame({'t': t})
    for i in range(3):
        q[f'bid{i + 1}'] = b[f'bids[{i}].price'].to_numpy(); q[f'bq{i + 1}'] = b[f'bids[{i}].amount'].to_numpy()
        q[f'ask{i + 1}'] = b[f'asks[{i}].price'].to_numpy(); q[f'aq{i + 1}'] = b[f'asks[{i}].amount'].to_numpy()
    q = q[(q.ask1 > q.bid1) & (q.t >= US_OPEN - 60) & (q.t < US_CLOSE)].reset_index(drop=True)
    secs = np.arange(US_OPEN, US_CLOSE)
    idx = np.searchsorted(q.t.to_numpy(), secs + 1, side='left') - 1
    g = q.iloc[np.clip(idx, 0, None)].reset_index(drop=True).drop(columns='t')
    g.insert(0, 'sec', secs)
    tsec = np.floor(q.t.to_numpy()).astype(int)
    inside = pd.DataFrame({'s': tsec, 'a': q.ask1, 'b': q.bid1}).groupby('s').agg(mn=('a', 'min'), mx=('b', 'max'))
    inside = inside.reindex(secs)
    prev_a = np.r_[g.ask1.iloc[0], g.ask1.to_numpy()[:-1]]
    prev_b = np.r_[g.bid1.iloc[0], g.bid1.to_numpy()[:-1]]
    g['min_ask'] = np.fmin(prev_a, inside.mn.to_numpy())
    g['max_bid'] = np.fmax(prev_b, inside.mx.to_numpy())
    agg = pd.DataFrame({'s': tsec, 'ofi': ofi_ticks(q), 'n': 1}).groupby('s').sum().reindex(secs).fillna(0)
    g['ofi'] = agg.ofi.to_numpy()
    g['n_ticks'] = agg.n.to_numpy()
    g['mid'] = (g.bid1 + g.ask1) / 2
    g['day'] = day
    return g


def original_label(g, H):
    """Original repo label (feature_engineering.ipynb, traded_label_one_second):
    1 if bid1_t > min(ask1 over (t, t+H]) -- the ask later drops strictly below today's bid."""
    from numpy.lib.stride_tricks import sliding_window_view
    a = g.min_ask.to_numpy()
    w = sliding_window_view(np.r_[a[1:], np.full(H, np.nan)], H)[:len(a)]
    y = (g.bid1.to_numpy() > np.nanmin(w, axis=1)).astype(float)
    y[len(g) - H:] = np.nan
    return y
