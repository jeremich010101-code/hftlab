"""Load the SGX A50 level-3 order book + trade files and build a 1-second grid.

Grid convention: row g is the book state at the END of second g (last tick with
t < g+1). A decision taken at row g can trade at row g's quotes (latency 0) or
row g+latency's quotes. Per-second extremes (min ask / max bid inside second g,
including the state carried in from g-1) are kept for label and fill checks.
"""
from typing import Optional

import numpy as np
import pandas as pd

TICK = 5.0                 # index points
SESSION = (9 * 3600 + 1, 15 * 3600 + 55 * 60)   # 09:00:01 .. 15:55:00 (auctions excluded)


def _to_sec(ts: pd.Series) -> np.ndarray:
    t = pd.to_datetime(ts.str.replace('D', ' '), format='%Y-%m-%d %H:%M:%S.%f')
    return (t.dt.hour * 3600 + t.dt.minute * 60 + t.dt.second + t.dt.microsecond / 1e6).to_numpy()


def load_ticks(path: str) -> pd.DataFrame:
    """Parse the 4-rows-per-snapshot file (TimeStamp row + 3 levels)."""
    o = pd.read_csv(path)
    d = {'t': _to_sec(o['Bid_Quantity'].iloc[0::4].reset_index(drop=True))}
    for lvl in (1, 2, 3):
        d[f'bid{lvl}'] = o['Bid'].iloc[lvl::4].astype(float).to_numpy() / 100
        d[f'ask{lvl}'] = o['Ask'].iloc[lvl::4].astype(float).to_numpy() / 100
        d[f'bq{lvl}'] = np.nan_to_num(o['Bid_Quantity'].iloc[lvl::4].astype(float).to_numpy())
        d[f'aq{lvl}'] = np.nan_to_num(o['Ask_Quantity'].iloc[lvl::4].astype(float).to_numpy())
    df = pd.DataFrame(d)
    ok = (df.ask1 > df.bid1) & (df.bid1 > 0)          # drop crossed / empty books (auctions)
    return df[ok].reset_index(drop=True)


def load_trades(path: str, quotes: pd.DataFrame, series: str = 'CNF14') -> pd.DataFrame:
    """Trades with aggressor sign from the quote just before each trade (Lee-Ready style)."""
    m = pd.read_csv(path)
    m = m[(m.Series == series) & (m.Trade == 'T') & (m.BidOrAsk == 'B')]   # one leg per fill
    tr = pd.DataFrame({'t': _to_sec(m.TimeStamp), 'px': m.Price / 100, 'qty': -m.QuantityDifference})
    tr = tr.sort_values('t')
    q = quotes[['t', 'bid1', 'ask1']].copy()
    q['t'] = q['t'] + 1e-9                              # strictly before the trade
    tr = pd.merge_asof(tr, q, on='t', direction='backward')
    mid = (tr.bid1 + tr.ask1) / 2
    tr['sign'] = np.where(tr.px >= tr.ask1, 1, np.where(tr.px <= tr.bid1, -1, np.sign(tr.px - mid)))
    return tr.dropna()


def ofi_ticks(q: pd.DataFrame) -> np.ndarray:
    """Level-1 order flow imbalance per tick (Cont, Kukanov & Stoikov 2014)."""
    pb, qb, pa, qa = (q[c].to_numpy() for c in ('bid1', 'bq1', 'ask1', 'aq1'))
    e = np.zeros(len(q))
    e[1:] = ((pb[1:] >= pb[:-1]) * qb[1:] - (pb[1:] <= pb[:-1]) * qb[:-1]
             - (pa[1:] <= pa[:-1]) * qa[1:] + (pa[1:] >= pa[:-1]) * qa[:-1])
    return e


def build_grid(book_path: str, trades_path: Optional[str] = None) -> pd.DataFrame:
    q = load_ticks(book_path)
    s0, s1 = SESSION
    secs = np.arange(s0, s1 + 1)
    tsec = np.floor(q.t.to_numpy()).astype(int)

    # last tick with t < g+1  -> index via searchsorted
    idx = np.searchsorted(q.t.to_numpy(), secs + 1, side='left') - 1
    g = q.iloc[idx].reset_index(drop=True).drop(columns='t')
    g.insert(0, 'sec', secs)

    # per-second extremes over ticks inside the second, plus the carried-in state
    inside = pd.DataFrame({'s': tsec, 'ask1': q.ask1, 'bid1': q.bid1})
    inside = inside[(inside.s >= s0) & (inside.s <= s1)].groupby('s').agg(mn=('ask1', 'min'), mx=('bid1', 'max'))
    inside = inside.reindex(secs)
    prev_ask = np.r_[g.ask1.iloc[0], g.ask1.to_numpy()[:-1]]
    prev_bid = np.r_[g.bid1.iloc[0], g.bid1.to_numpy()[:-1]]
    g['min_ask'] = np.fmin(prev_ask, inside.mn.to_numpy())
    g['max_bid'] = np.fmax(prev_bid, inside.mx.to_numpy())

    # tick activity and OFI aggregated per second
    e = ofi_ticks(q)
    agg = pd.DataFrame({'s': tsec, 'ofi': e, 'n': 1}).groupby('s').sum().reindex(secs).fillna(0)
    g['ofi'] = agg.ofi.to_numpy()
    g['n_ticks'] = agg.n.to_numpy()

    if trades_path:
        tr = load_trades(trades_path, q)
        tr['s'] = np.floor(tr.t).astype(int)
        ta = (tr.assign(sv=tr.sign * tr.qty).groupby('s')[['sv', 'qty']].sum()
              .reindex(secs).fillna(0))
        g['signed_vol'] = ta.sv.to_numpy()
        g['volume'] = ta.qty.to_numpy()
    g['mid'] = (g.bid1 + g.ask1) / 2
    return g
