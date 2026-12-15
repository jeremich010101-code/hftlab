"""User's drop label + the repo's 10 s rolling scheme on one IEX DEEP day (regular hours, 1 s grid).

Label   : y_t = 1 if min IEX best ask over (t, t+600 s] <= best bid_t * (1 - 8 bps), else 0
          (min ask per second taken from every top-of-book change, not just the 1 s snapshot).
Features: book features for N levels per side (experiments/levels_iex.features), N = 1, 3, 5, 10.
Scheme  : hft.walkforward.original_rolling - 30 min rolling train, 5 models GridSearchCV(cv=5),
          best-CV model predicts the next 10 s, step 10 s. purge=1 drops the last H train rows,
          whose labels are not known yet at decision time; purge=0 is the original (leaky) way.
Trading : short at bid on the last row of each 10 s window when predicted 1; exit at the 8 bps
          target (resting buy) or at ask after H. Gross bps reported; IEX fees are ~0.05 bps.
Output  : results/iex_rolling/<SYM>_<date>_summary.csv, per-config pickles.
Usage   : python experiments/rolling_iex.py D:/Ron-Workspace/Research/Trading/downloads 20261030
"""
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, '.')
from experiments.levels_iex import book_grid, features
from hft.backtest import simulate_bps, summarize
from hft.evaluate import clf_metrics, known_label_baseline, leaky_last_label_baseline
from hft.labels import drop_label
from hft.walkforward import original_rolling

H = 600
THETA = 0.0008
LEVELS = [1, 3, 5, 10]
OUT = 'results/iex_rolling'


def grid(root, date, s):
    px, qty = book_grid(root, date, s)
    b3 = pd.read_parquet(os.path.join(root, 'iex', 'book', f'{s}_{date}_book3.parquet'))
    sec = b3.ts.dt.ceil('1s')                               # changes in (t-1, t] belong to row t
    g = pd.DataFrame({'bid1': px[(1, 1)], 'ask1': px[(-1, 1)]})
    g['min_ask'] = b3.ask1.where(b3.ask1 > 0).groupby(sec).min().reindex(g.index)
    g['max_bid'] = b3.bid1.where(b3.bid1 > 0).groupby(sec).max().reindex(g.index)
    g['min_ask'] = g[['min_ask', 'ask1']].min(1)            # no change in that second -> snapshot
    g['max_bid'] = g[['max_bid', 'bid1']].max(1)
    return g.reset_index(drop=True), px, qty


def evaluate(o, g, y):
    rows, pred = o['rows'], o['pred']
    m = clf_metrics(y[rows], pred)
    rec = dict(levels=o['levels'], purge=o['purge'], secs=round(o['secs']), **m)
    rec['acc_majority'] = max(m['pos_rate'], 1 - m['pos_rate'])
    tp = (pred == 1) & (y[rows] == 1)
    rec['precision'] = tp.sum() / max((pred == 1).sum(), 1)
    rec['recall'] = tp.sum() / max((y[rows] == 1).sum(), 1)
    rec['acc_leaky_last'] = clf_metrics(y[rows], leaky_last_label_baseline(y, rows, 10))['acc']
    rec['acc_known_last'] = clf_metrics(y[rows], known_label_baseline(y, rows, H))['acc']
    sig = o['dec_rows'][o['dec_pred'] == 1]
    for mode in ('tp', 'time'):
        s = summarize(simulate_bps(g, sig, -1, H, THETA, mode, taker_bps=0, maker_bps=0, tick=0.01))
        a = summarize(simulate_bps(g, o['dec_rows'], -1, H, THETA, mode, taker_bps=0, maker_bps=0, tick=0.01))
        rec['trades'] = s['trades']
        rec[f'gross_bps_{mode}'] = s['gross_per_trade']
        rec[f'always_short_bps_{mode}'] = a['gross_per_trade']
    return rec


def main(root, date, symbols='SPY,QQQ', purges='1,0'):
    os.makedirs(OUT, exist_ok=True)
    for s in symbols.split(','):
        g, px, qty = grid(root, date, s)
        y = drop_label(g, H, THETA)
        print(f'\n== {s} {date}: {len(g):,} s, label base rate {np.nanmean(y):.3f} '
              f'(rows with label {np.isfinite(y).sum():,})', flush=True)
        recs = []
        for p in map(int, purges.split(',')):
            for n in LEVELS:
                path = f'{OUT}/{s}_{date}_L{n}_{"purged" if p else "leaky"}.pkl'
                if os.path.exists(path):
                    o = pickle.load(open(path, 'rb'))
                else:
                    X = features(px, qty, n)[0].reset_index(drop=True)
                    X = X.fillna(X.max() * 2 + 1).fillna(0)
                    t0 = time.time()
                    res = original_rolling(X.values, y, H, train_len=1800, test_len=10, purge=bool(p))
                    o = {'levels': n, 'purge': p, 'secs': time.time() - t0,
                         'rows': np.concatenate([r['rows'] for r in res]),
                         'pred': np.concatenate([r['pred'] for r in res]).astype(float),
                         'dec_rows': np.array([r['rows'][-1] for r in res]),
                         'dec_pred': np.array([r['pred'][-1] for r in res], dtype=float),
                         'best': [r['best'] for r in res]}
                    pickle.dump(o, open(path, 'wb'))
                r = evaluate(o, g, y)
                recs.append(r)
                print(f"[L{n} {'purged' if p else 'leaky'}] {r['secs']}s acc {r['acc']:.3f} (majority "
                      f"{r['acc_majority']:.3f}) prec {r['precision']:.3f} rec {r['recall']:.3f} "
                      f"mcc {r['mcc']:.3f} trades {r['trades']} gross tp {r['gross_bps_tp']:.2f} bps "
                      f"(always short {r['always_short_bps_tp']:.2f})", flush=True)
                pd.DataFrame(recs).to_csv(f'{OUT}/{s}_{date}_summary.csv', index=False)


if __name__ == '__main__':
    main(*sys.argv[1:])
