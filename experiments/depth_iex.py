"""Full-book depth profile of one IEX DEEP day (regular hours), from <SYM>_<date>_updates.parquet.
Book rebuilt once per second with hft.iex.replay. Also checks replayed top 3 against the old book3 file.
Output: results/iex_depth/<SYM>_<date>_{levels,bands}.csv
Usage: python experiments/depth_iex.py D:/Ron-Workspace/Research/Trading/downloads 20261030
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, '.')
from hft.iex import replay

BANDS_C = [1, 2, 5, 10, 25, 50, 100, 500]                   # cents from mid
FILL = [100, 500, 1000, 5000, 10000]                        # shares to sweep


def main(root, date, symbols='SPY,QQQ'):
    book_dir = os.path.join(root, 'iex', 'book')
    out = 'results/iex_depth'
    os.makedirs(out, exist_ok=True)
    d = pd.Timestamp(date)
    times = pd.date_range(d + pd.Timedelta('09:30:01'), d + pd.Timedelta('15:59:59'), freq='1s',
                          tz='America/New_York').tz_convert('UTC').tz_localize(None)
    for s in symbols.split(','):
        up = pd.read_parquet(os.path.join(book_dir, f'{s}_{date}_updates.parquet'))
        bk = replay(up, times)
        bk = bk[bk['size'] > 0]
        best = bk[bk.level == 1].pivot(index='time', columns='side', values='price')
        mid = ((best[1] + best[-1]) / 2).rename('mid')
        bk = bk.join(mid, on='time')
        bk['dist_c'] = ((bk.price - bk.mid).abs() * 100)
        n = len(times)
        print(f'\n== {s} {date}: {len(up):,} updates, {n:,} one-second books', flush=True)

        nlev = bk.groupby(['time', 'side']).size().unstack()
        print(f' levels per side: bid median {nlev[1].median():.0f} (p10 {nlev[1].quantile(.1):.0f}, '
              f'p90 {nlev[1].quantile(.9):.0f}), ask median {nlev[-1].median():.0f} '
              f'(p10 {nlev[-1].quantile(.1):.0f}, p90 {nlev[-1].quantile(.9):.0f})')
        far = bk.groupby(['time', 'side']).dist_c.max().unstack()
        print(f' farthest level from mid (cents): bid median {far[1].median():.0f}, ask median {far[-1].median():.0f}')
        tot = bk.groupby(['time', 'side'])['size'].sum().unstack()
        print(f' total resting shares: bid median {tot[1].median():,.0f}, ask median {tot[-1].median():,.0f}')

        lv = bk[bk.level <= 20].groupby(['side', 'level']).agg(
            present=('size', lambda x: len(x) / n), qty_median=('size', 'median'),
            dist_c_median=('dist_c', 'median')).reset_index()
        lv.to_csv(f'{out}/{s}_{date}_levels.csv', index=False)
        print(' per level (bid side):')
        print(lv[lv.side == 1].drop(columns='side').head(10).round(3).to_string(index=False))

        rows = []
        for sd in (1, -1):
            g = bk[bk.side == sd]
            for c in BANDS_C:
                cum = g[g.dist_c <= c].groupby('time')['size'].sum().reindex(best.index, fill_value=0)
                rows.append(dict(side=sd, band_c=c, shares_median=cum.median(), shares_p10=cum.quantile(.1),
                                 notional_k=cum.median() * mid.median() / 1e3))
        bands = pd.DataFrame(rows)
        bands.to_csv(f'{out}/{s}_{date}_bands.csv', index=False)
        print(' cumulative shares within X cents of mid:')
        print(bands.pivot(index='band_c', columns='side', values='shares_median')
              .rename(columns={1: 'bid', -1: 'ask'}).to_string())

        # cost to sweep N shares by market order on IEX alone, in bps vs mid
        g = bk.sort_values(['time', 'side', 'level'])
        g['cum'] = g.groupby(['time', 'side'])['size'].cumsum()
        print(' sweep cost on IEX alone (bps vs mid, median; share of seconds IEX book is deep enough):')
        for q in FILL:
            for sd, name in ((-1, 'buy'), (1, 'sell')):
                h = g[g.side == sd].copy()
                h['take'] = np.minimum(h['size'], np.maximum(q - (h.cum - h['size']), 0))
                h['val'] = h['take'] * h['price']
                agg = h.groupby('time')[['take', 'val']].sum()
                ok = agg['take'] >= q
                m = mid.reindex(agg.index)
                cost = ((agg['val'] / agg['take'] - m).abs() / m * 1e4)[ok]
                print(f'  {name} {q:>6,}: {cost.median():6.2f} bps, deep enough {ok.mean():.0%}')

        b3_path = os.path.join(book_dir, f'{s}_{date}_book3.parquet')
        if os.path.exists(b3_path):
            b3 = pd.read_parquet(b3_path)
            ref = pd.merge_asof(pd.DataFrame({'time': best.index}), b3.rename(columns={'ts': 'time'}), on='time')
            ok = np.isclose(ref.bid1.values, best[1].values) & np.isclose(ref.ask1.values, best[-1].values)
            print(f' check vs top-3 file: best bid/ask match in {ok.mean():.2%} of seconds')


if __name__ == '__main__':
    main(*sys.argv[1:])
