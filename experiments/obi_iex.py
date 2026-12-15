"""Order book imbalance signal on one IEX DEEP day (SPY, QQQ), same idea as run_obi_tardis.py.

Grid: book at the end of every second, US cash hours 13:30-20:00 UTC (23,400 s).
Features (IEX top-3 book only):
  obi1      (bq1 - aq1) / (bq1 + aq1)
  obi3      same on summed L1-L3 size
  obi3w     L1-L3 with weights 1, 1/2, 1/3
  micro     (micro-price - mid) / mid in bps, micro = (bid1*aq1 + ask1*bq1) / (bq1 + aq1)
  ofi_10/60 order flow imbalance (Cont et al.) at L1 summed over 10 / 60 s, scaled by mean L1 size
  spread    ask1 - bid1 in bps
Target: forward IEX mid return over H seconds, in bps.
One day only, so no model fitting: Spearman IC per 30 min block (13 blocks, t-stat across blocks)
and the mean forward move in the top / bottom 5 % of each feature (the most a taker could catch).
Output: results/obi_iex/{ic,tails}.csv
Usage: python experiments/obi_iex.py D:/Ron-Workspace/Research/Trading/downloads 20261030
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HS = (1, 5, 10, 30, 60, 300)
FEATS = ('obi1', 'obi3', 'obi3w', 'micro', 'ofi_10', 'ofi_60')


def per_second(book, date):
    t0 = pd.Timestamp(date) + pd.Timedelta(hours=13, minutes=30)
    grid = pd.date_range(t0, t0 + pd.Timedelta(hours=6, minutes=30), freq='1s', inclusive='left')
    b = book.copy()
    # OFI at L1 per event, then summed per second (Cont, Kukanov, Stoikov 2014)
    bp, bq, ap, aq = b.bid1.to_numpy(), b.bid_qty1.to_numpy(), b.ask1.to_numpy(), b.ask_qty1.to_numpy()
    e = np.zeros(len(b))
    e[1:] = (np.where(bp[1:] >= bp[:-1], bq[1:], 0) - np.where(bp[1:] <= bp[:-1], bq[:-1], 0)
             - np.where(ap[1:] <= ap[:-1], aq[1:], 0) + np.where(ap[1:] >= ap[:-1], aq[:-1], 0))
    b['ofi'] = e
    b = b.set_index('ts')
    ofi = b.ofi.resample('1s', label='right', closed='right').sum().reindex(grid, fill_value=0.0)
    last = b.drop(columns='ofi').reset_index().drop_duplicates('ts', keep='last')
    g = pd.merge_asof(pd.DataFrame({'ts': grid}), last, on='ts')          # book at end of second
    mid = (g.bid1 + g.ask1) / 2
    l1 = (g.bid_qty1 + g.ask_qty1).mean()
    f = pd.DataFrame({'ts': g.ts, 'mid': mid, 'spread': (g.ask1 - g.bid1) / mid * 1e4})
    f['obi1'] = (g.bid_qty1 - g.ask_qty1) / (g.bid_qty1 + g.ask_qty1)
    bs = g.bid_qty1 + g.bid_qty2 + g.bid_qty3
    as_ = g.ask_qty1 + g.ask_qty2 + g.ask_qty3
    f['obi3'] = (bs - as_) / (bs + as_)
    bw = g.bid_qty1 + g.bid_qty2 / 2 + g.bid_qty3 / 3
    aw = g.ask_qty1 + g.ask_qty2 / 2 + g.ask_qty3 / 3
    f['obi3w'] = (bw - aw) / (bw + aw)
    micro = (g.bid1 * g.ask_qty1 + g.ask1 * g.bid_qty1) / (g.bid_qty1 + g.ask_qty1)
    f['micro'] = (micro - mid) / mid * 1e4
    o = ofi.to_numpy() / l1
    f['ofi_10'] = pd.Series(o).rolling(10, min_periods=1).sum().to_numpy()
    f['ofi_60'] = pd.Series(o).rolling(60, min_periods=1).sum().to_numpy()
    m = mid.to_numpy()
    for H in HS:
        f[f'fwd_{H}'] = np.r_[(m[H:] / m[:-H] - 1) * 1e4, np.full(H, np.nan)]
    return f


def main(root, date):
    ics, tails = [], []
    for sym in ('SPY', 'QQQ'):
        book = pd.read_parquet(os.path.join(root, 'iex', 'book', f'{sym}_{date}_book3.parquet'))
        f = per_second(book, date)
        f['block'] = np.arange(len(f)) // 1800
        print(f'{sym}: median spread {f.spread.median():.2f} bps, '
              f'mean |1 s mid change| {f.mid.diff().abs().mean() / f.mid.mean() * 1e4:.3f} bps', flush=True)
        for H in HS:
            y = f'fwd_{H}'
            for c in FEATS:
                bl = [spearmanr(d[c], d[y], nan_policy='omit').correlation for _, d in f.groupby('block')]
                bl = np.array(bl)
                d = f[[c, y, 'spread']].dropna()
                hi, lo = d[c] >= d[c].quantile(0.95), d[c] <= d[c].quantile(0.05)
                ics.append({'sym': sym, 'H': H, 'feature': c,
                            'ic': spearmanr(d[c], d[y]).correlation, 'ic_block_mean': bl.mean(),
                            't_blocks': bl.mean() / (bl.std(ddof=1) / np.sqrt(len(bl))),
                            'same_sign_blocks': max((bl > 0).sum(), (bl < 0).sum()), 'n_blocks': len(bl)})
                tails.append({'sym': sym, 'H': H, 'feature': c,
                              'top5_fwd_bps': d.loc[hi, y].mean(), 'bot5_fwd_bps': d.loc[lo, y].mean(),
                              'spread_bps_top5': d.loc[hi, 'spread'].mean(),
                              'spread_bps_bot5': d.loc[lo, 'spread'].mean()})
    out = 'results/obi_iex'
    os.makedirs(out, exist_ok=True)
    ic, tl = pd.DataFrame(ics), pd.DataFrame(tails)
    ic.to_csv(f'{out}/ic.csv', index=False)
    tl.to_csv(f'{out}/tails.csv', index=False)
    pd.set_option('display.width', 200)
    print(ic.round(3).to_string(index=False))
    print(tl.round(3).to_string(index=False))


if __name__ == '__main__':
    main(*sys.argv[1:])
