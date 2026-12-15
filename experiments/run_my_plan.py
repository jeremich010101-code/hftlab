"""Plan B (redesign): purged walk-forward, predict every second, pooled OOS evaluation,
event-driven backtest with one position at a time, 1 s latency, fees + slippage.

Labels (theta = 0.1%, horizons 30-600 s):
  drop : user's label (short-only) - isolates the effect of the validation fix vs Plan A
  tb   : symmetric first-touch label. Two binary models: p_up = P(long target first),
         p_dn = P(short target first). Go long if p_up >= thr_up and p_up > p_dn, short if
         p_dn >= thr_dn and p_dn > p_up.
Models : logistic regression (scaled, balanced) and LightGBM (balanced, regularised).
Training: expanding window from 09:00, rows used only if r + H < refit time T (label known),
          refit every 300 s, first predictions after 1 h warm-up. Thresholds chosen on an inner
          purged validation block (last 25% of known rows).
Backtest: market entry at t+1 s; exit at the 0.1% target (resting limit), at the opposite
          0.1% level (stop, market) or at H (market). Costs as Plan A.
"""
import argparse
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hft.backtest import simulate, summarize
from hft.data import build_grid
from hft.evaluate import block_bootstrap_ci, clf_metrics, known_label_baseline
from hft.features import original_features, short_features
from hft.labels import drop_label, triple_barrier_label
from hft.walkforward import default_models, purged_walkforward

THETA = 0.001
FEES = [(1.5, 0), (1.5, 1)]
WARMUP, RETRAIN, LATENCY = 3600, 300, 1


def fit_one(X, y, H, model, tag, out_dir):
    if THETA != 0.001:
        tag += f'_th{THETA}'
    path = os.path.join(out_dir, tag + '.pkl')
    if os.path.exists(path):
        return pickle.load(open(path, 'rb'))
    t0 = time.time()
    p, thr, q90 = purged_walkforward(X, y, H, model, retrain=RETRAIN, warmup=WARMUP)
    o = {'p': p, 'thr': thr, 'q90': q90, 'secs': time.time() - t0}
    pickle.dump(o, open(path, 'wb'))
    return o


def backtest_rows(g, rows, sides, H):
    res = {}
    for fee, slip in FEES:
        for mode in ('time', 'barrier'):
            tr = simulate(g, rows, sides, H, THETA, mode, fee, slip, latency=LATENCY, one_position=True)
            s = summarize(tr)
            sfx = f'{mode}_f{fee}_s{slip}'
            res['trades'] = s['trades']
            res[f'net_{sfx}'] = s['net_pts']
            res[f'npt_{sfx}'] = s['net_per_trade']
            if mode == 'barrier' and slip == 0:
                res['gross_per_trade'] = s['gross_per_trade']
                res['hit'] = s['hit_rate']
                res['net_ci'] = block_bootstrap_ci(tr['net'], 3)
    return res


def eval_drop(g, X, feat, H, mname, model, out_dir):
    y = drop_label(g, H, THETA)
    o = fit_one(X, y, H, model, f'B_drop_{feat}_{mname}_H{H}', out_dir)
    rows = np.flatnonzero(~np.isnan(o['p']) & ~np.isnan(y))
    recs = []
    for rule in ('bal', 'q90'):
        t = o['thr'] if rule == 'bal' else o['q90']
        yhat = (o['p'] >= t).astype(float)
        r = {'plan': 'B', 'theta': THETA, 'label': 'drop', 'feat': feat, 'model': mname, 'H': H, 'rule': rule}
        r.update(clf_metrics(y[rows], yhat[rows], o['p'][rows]))
        kb = clf_metrics(y[rows], known_label_baseline(y, rows, H))
        r['mcc_known_last'], r['acc_known_last'] = kb['mcc'], kb['acc']
        r['acc_majority'] = max(r['pos_rate'], 1 - r['pos_rate'])
        sig = np.flatnonzero((yhat == 1) & ~np.isnan(o['p']))
        r.update(backtest_rows(g, sig, -1, H))
        recs.append(r)
    return recs


def eval_tb(g, X, feat, H, mname, model, out_dir):
    tb = triple_barrier_label(g, H, THETA)
    y_up = np.where(np.isnan(tb), np.nan, (tb == 1).astype(float))
    y_dn = np.where(np.isnan(tb), np.nan, (tb == -1).astype(float))
    ou = fit_one(X, y_up, H, model, f'B_tbup_{feat}_{mname}_H{H}', out_dir)
    od = fit_one(X, y_dn, H, model, f'B_tbdn_{feat}_{mname}_H{H}', out_dir)
    ok = ~np.isnan(ou['p']) & ~np.isnan(od['p'])
    rows = np.flatnonzero(ok & ~np.isnan(tb))
    recs = []
    for rule in ('bal', 'q90'):
        tu = ou['thr'] if rule == 'bal' else ou['q90']
        td = od['thr'] if rule == 'bal' else od['q90']
        long_ = ok & (ou['p'] >= tu) & (ou['p'] > od['p'])
        short = ok & (od['p'] >= td) & (od['p'] > ou['p'])
        r = {'plan': 'B', 'theta': THETA, 'label': 'tb', 'feat': feat, 'model': mname, 'H': H, 'rule': rule}
        mu = clf_metrics(y_up[rows], long_[rows].astype(float), ou['p'][rows])
        md = clf_metrics(y_dn[rows], short[rows].astype(float), od['p'][rows])
        r.update({'n': mu['n'], 'pos_rate_up': mu['pos_rate'], 'pos_rate_dn': md['pos_rate'],
                  'auc_up': mu['auc'], 'auc_dn': md['auc'], 'mcc_up': mu['mcc'], 'mcc_dn': md['mcc'],
                  'bal_acc_up': mu['bal_acc'], 'bal_acc_dn': md['bal_acc']})
        sig = np.flatnonzero(long_ | short)
        sides = np.where(long_[sig], 1, -1)
        r['n_long'], r['n_short'] = int(long_.sum()), int(short.sum())
        r.update(backtest_rows(g, sig, sides, H))
        recs.append(r)
    return recs


def benchmarks(g, H):
    """Rule-based references traded exactly like the models (same OOS period)."""
    from hft.features import short_features as sf
    f = sf(g)
    oos = np.arange(WARMUP, len(g) - H)
    recs = []
    for name, side in (('always_short', -1), ('always_long', 1)):
        recs.append({'plan': 'B', 'theta': THETA, 'label': 'bench', 'model': name, 'H': H,
                     **backtest_rows(g, oos, side, H)})
    obi = f.obi_l1.values[oos]
    for q in (0.9,):
        hi, lo = np.quantile(f.obi_l1.values[:WARMUP], [q, 1 - q])   # thresholds from warm-up only
        sig = oos[(obi >= hi) | (obi <= lo)]
        sides = np.where(f.obi_l1.values[sig] >= hi, 1, -1)
        recs.append({'plan': 'B', 'theta': THETA, 'label': 'bench', 'model': f'obi_l1_q{q}', 'H': H,
                     **backtest_rows(g, sig, sides, H)})
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--horizons', default='30,60,120,300,600')
    ap.add_argument('--out', default='results/planB')
    ap.add_argument('--theta', type=float, default=0.001)
    a = ap.parse_args()
    global THETA
    THETA = a.theta
    os.makedirs(a.out, exist_ok=True)
    g = build_grid('data/order_book_3_2014_1_2.csv', 'data/CN_Futures_2014.01.02.csv')
    feats = {'short': short_features(g).values, 'original': original_features(g).values}
    models = default_models()
    recs = []
    for H in map(int, a.horizons.split(',')):
        recs += benchmarks(g, H)
        for mname, model in models.items():
            for feat in ('short', 'original'):
                recs += eval_drop(g, feats[feat], feat, H, mname, model, a.out)
            recs += eval_tb(g, feats['short'], 'short', H, mname, model, a.out)
            print(f'H={H} {mname} done', flush=True)
        pd.DataFrame(recs).to_csv(os.path.join(a.out, 'summary.csv'), index=False)


if __name__ == '__main__':
    main()
