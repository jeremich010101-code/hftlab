"""Step 1: exit rules (stop-loss / target / time limit), chosen on DEV days only.

Protocol (fixed before looking at results):
  1. Out-of-sample probabilities for every dev day are produced by the same expanding
     walk-forward as run_binance.py (train on all earlier dev days, refit every 10 days).
     Hold-out probabilities come from one model trained on all dev days.
  2. Grid on dev days, per symbol x side x label (theta, H):
       entry threshold q in {0.95, 0.99} (quantile of training predictions)
       take-profit = theta, stop-loss in {0.5, 1.0, 1.5} x theta, time limit in {0.5, 1.0} x H
  3. Selection score on dev: mean daily net bps, required to be positive on BOTH halves of the
     dev period (stability), with >= 30 trades. Ties broken by the lower worst-day loss.
  4. Exactly the selected rule(s) are run once on hold-out (with --hold). Nothing else.
Costs: taker 4 bps, maker 0 bps, 1 tick slippage variant reported alongside.
"""
import argparse
import itertools
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_binance as rb
from hft.exits import bracket

THETAS = (0.001, 0.002)
HORIZONS = (300, 600, 900, 1200, 1800)
SL_MULT = (0.5, 1.0, 1.5)
T_MULT = (0.5, 1.0)
QS = (0.95, 0.99)
STEP = 10


def oos_probs(symbol, days, theta, H, side, cache):
    """Per-day OOS probabilities on decision rows + per-model training thresholds."""
    path = os.path.join(cache, f'probs_{symbol}_{"short" if side < 0 else "long"}_th{theta}_H{H}.pkl')
    if os.path.exists(path):
        return pickle.load(open(path, 'rb'))
    names = sorted(days)
    n_dev = int(len(names) * 0.6)
    dev, hold = names[:n_dev], names[n_dev:]
    res = {}

    def predict(model, thr, test_names, split):
        for d in test_names:
            g, f = days[d]
            rows = np.arange(0, len(g) - 2, STEP)
            res[d] = {'split': split, 'rows': rows, 'p': model.predict_proba(f.values[rows])[:, 1], 'thr': thr}

    for i in range(20, n_dev, 10):
        X, y = rb.stack(days, dev[:i], H, theta, side)
        if y.sum() < 50:
            continue
        m = rb.make_model().fit(X, y)
        pt = m.predict_proba(X)[:, 1]
        predict(m, {q: float(np.quantile(pt, q)) for q in QS}, dev[i:i + 10], 'dev')
    X, y = rb.stack(days, dev, H, theta, side)
    m = rb.make_model().fit(X, y)
    pt = m.predict_proba(X)[:, 1]
    predict(m, {q: float(np.quantile(pt, q)) for q in QS}, hold, 'hold')
    pickle.dump(res, open(path, 'wb'))
    return res


def run_rule(days, probs, split, side, q, tp, sl, T, slip=0.0):
    out = []
    for d, r in probs.items():
        if r['split'] != split:
            continue
        g = days[d][0]
        sig = r['rows'][r['p'] >= r['thr'][q]]
        tr = bracket(g, sig, side, tp, sl, T, slip_ticks=slip)
        out.append({'day': d, 'net': tr['net'].sum(), 'trades': len(tr['net']),
                    'tp': (tr['kind'] == 0).sum(), 'sl': (tr['kind'] == 1).sum(), 'time': (tr['kind'] == 2).sum()})
    return pd.DataFrame(out)


def score(x):
    if x.trades.sum() < 30:
        return None
    half = len(x) // 2
    a, b = x.net.iloc[:half].sum(), x.net.iloc[half:].sum()
    return {'mean_day': x.net.mean(), 'total': x.net.sum(), 'h1': a, 'h2': b, 'stable': a > 0 and b > 0,
            'trades': int(x.trades.sum()), 'tp_rate': x.tp.sum() / max(x.trades.sum(), 1),
            'sl_rate': x.sl.sum() / max(x.trades.sum(), 1), 'worst_day': x.net.min(),
            'pos_days': (x.net > 0).mean(), 't_stat': x.net.mean() / (x.net.std(ddof=1) / np.sqrt(len(x)) + 1e-12)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--symbols', default='SPYUSDT,QQQUSDT')
    ap.add_argument('--out', default='results/exits')
    ap.add_argument('--hold', action='store_true', help='run the frozen selection on hold-out once')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sel_path = os.path.join(a.out, 'selected.csv')
    if a.hold:
        sel = pd.read_csv(sel_path)
        rows = []
        for s, grp in sel.groupby('symbol'):
            days = rb.load(s, 'results/binance')
            for _, c in grp.iterrows():
                side = -1 if c.side == 'short' else 1
                probs = oos_probs(s, days, c.theta, int(c.H), side, a.out)
                args = (days, probs, 'hold', side, c.q, c.theta * 1e4, c.sl_mult * c.theta * 1e4, int(c.T_mult * c.H))
                x, xs = run_rule(*args), run_rule(*args, slip=1.0)
                sc = score(x) or {'total': x.net.sum(), 'trades': int(x.trades.sum())}
                rows.append({**c.to_dict(), **{f'hold_{k}': v for k, v in sc.items()},
                             'hold_total_slip': xs.net.sum(), 'hold_days': len(x)})
                x.to_csv(os.path.join(a.out, f'hold_days_{s}_{c.side}_th{c.theta}_H{int(c.H)}.csv'), index=False)
        pd.DataFrame(rows).to_csv(os.path.join(a.out, 'holdout_result.csv'), index=False)
        print(pd.DataFrame(rows).round(3).T.to_string())
        return

    grid_rows = []
    for s in a.symbols.split(','):
        days = rb.load(s, 'results/binance')
        for theta, H, side in itertools.product(THETAS, HORIZONS, (-1, 1)):
            t0 = time.time()
            probs = oos_probs(s, days, theta, H, side, a.out)
            for q, slm, tm in itertools.product(QS, SL_MULT, T_MULT):
                x = run_rule(days, probs, 'dev', side, q, theta * 1e4, slm * theta * 1e4, int(tm * H))
                sc = score(x)
                if sc:
                    grid_rows.append({'symbol': s, 'side': 'short' if side < 0 else 'long', 'theta': theta,
                                      'H': H, 'q': q, 'sl_mult': slm, 'T_mult': tm, **sc})
            print(f'{s} {"short" if side < 0 else "long "} th={theta} H={H} [{time.time() - t0:.0f}s]', flush=True)
            pd.DataFrame(grid_rows).to_csv(os.path.join(a.out, 'dev_grid.csv'), index=False)
    gr = pd.DataFrame(grid_rows)
    # selection: best stable rule per symbol x side (positive on both dev halves, >= 30 trades)
    st = gr[gr.stable & (gr.mean_day > 0)]
    sel = (st.sort_values(['mean_day', 'worst_day'], ascending=[False, False])
             .groupby(['symbol', 'side']).head(1))
    sel.to_csv(sel_path, index=False)
    print('\nDEV grid: %d rules, %d stable & positive' % (len(gr), len(st)))
    print('SELECTED:'); print(sel.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
