"""Plan A (user): original rolling pipeline + new label + horizons 30-600 s + new short features.

Label   : y_t = 1 if min(Ask1 over (t, t+H]) <= Bid1_t * (1 - 0.1%)
Models  : the repo's 5 models / grids, GridSearchCV(cv=5), best-CV model per window
Scheme  : 30-min rolling train, 10 s test, step 10 s (as model_fitting.ipynb)
Trading : at the end of each 10 s window, if prediction == 1 open a SHORT at Bid1 (label 1 means
          the price falls), close after H seconds at Ask1 (market). Overlapping trades allowed.
          Variant 'tp': also rest a buy limit at the 0.1% target, close at H if not filled.
Costs   : fee per side in index points (1 pt = US$1), slippage in ticks per market order.

Runs both purge=False (as the original, labels of the last H training rows leak the test
period) and purge=True (those rows dropped).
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
from hft.evaluate import (block_bootstrap_ci, clf_metrics, known_label_baseline,
                          leaky_last_label_baseline)
from hft.features import original_features, short_features
from hft.labels import drop_label
from hft.walkforward import original_rolling

THETA = 0.001
FEES = [(1.5, 0), (1.5, 1)]          # (fee pts/side, slippage ticks/market order)


def run(H, feat_name, purge, g, feats, out_dir):
    tag = f'A_{feat_name}_H{H}_{"purged" if purge else "leaky"}' + ('' if THETA == 0.001 else f'_th{THETA}')
    path = os.path.join(out_dir, tag + '.pkl')
    if os.path.exists(path):
        return pickle.load(open(path, 'rb'))
    y = drop_label(g, H, THETA)
    t0 = time.time()
    res = original_rolling(feats[feat_name].values, y, H, train_len=1800, test_len=10, purge=purge)
    rows = np.concatenate([r['rows'] for r in res])
    pred = np.concatenate([r['pred'] for r in res]).astype(float)
    dec_rows = np.array([r['rows'][-1] for r in res])
    dec_pred = np.array([r['pred'][-1] for r in res], dtype=float)
    out = {'tag': tag, 'H': H, 'feat': feat_name, 'purge': purge, 'secs': time.time() - t0,
           'rows': rows, 'pred': pred, 'dec_rows': dec_rows, 'dec_pred': dec_pred,
           'best': [r['best'] for r in res], 'cv': np.array([r['cv'] for r in res])}
    pickle.dump(out, open(path, 'wb'))
    return out


def evaluate(o, g):
    H = o['H']
    y = drop_label(g, H, THETA)
    rows, pred = o['rows'], o['pred']
    rec = {'plan': 'A', 'theta': THETA, 'feat': o['feat'], 'H': H, 'purge': o['purge'],
           'mean_cv': float(np.nanmean(o['cv']))}
    m = clf_metrics(y[rows], pred)
    rec.update({f'{k}': v for k, v in m.items()})
    rec['acc_majority'] = max(m['pos_rate'], 1 - m['pos_rate'])
    rec['acc_leaky_last'] = clf_metrics(y[rows], leaky_last_label_baseline(y, rows, 10))['acc']
    kb = clf_metrics(y[rows], known_label_baseline(y, rows, H))
    rec['acc_known_last'], rec['mcc_known_last'] = kb['acc'], kb['mcc']
    # trading on the decision rows
    sig = o['dec_rows'][o['dec_pred'] == 1]
    all_dec = o['dec_rows']
    for fee, slip in FEES:
        for mode in ('time', 'tp'):
            tr = simulate(g, sig, -1, H, THETA, mode, fee, slip)
            s = summarize(tr)
            sfx = f'{mode}_f{fee}_s{slip}'
            rec[f'trades'] = s['trades']
            rec[f'net_{sfx}'] = s['net_pts']
            rec[f'npt_{sfx}'] = s['net_per_trade']
            if mode == 'time' and slip == 0:
                rec['gross_per_trade_time'] = s['gross_per_trade']
                rec['hit_time'] = s['hit_rate']
                # CI on total net with blocks of H/10 decisions (trades overlap for H s)
                rec['net_time_ci'] = block_bootstrap_ci(tr['net'], max(1, H // 10))
                # random-entry benchmark: short at every decision row (always-1)
                rec['net_always_short'] = summarize(simulate(g, all_dec, -1, H, THETA, mode, fee, slip))['net_pts']
                rec['npt_always_short'] = summarize(simulate(g, all_dec, -1, H, THETA, mode, fee, slip))['net_per_trade']
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--horizons', default='30,60,120,300,600')
    ap.add_argument('--feats', default='short,original')
    ap.add_argument('--purge', default='0,1')
    ap.add_argument('--out', default='results/planA')
    ap.add_argument('--theta', type=float, default=0.001)
    a = ap.parse_args()
    global THETA
    THETA = a.theta
    os.makedirs(a.out, exist_ok=True)
    g = build_grid('data/order_book_3_2014_1_2.csv', 'data/CN_Futures_2014.01.02.csv')
    feats = {'short': short_features(g), 'original': original_features(g)}
    recs = []
    for feat in a.feats.split(','):
        for H in map(int, a.horizons.split(',')):
            for p in map(int, a.purge.split(',')):
                o = run(H, feat, bool(p), g, feats, a.out)
                r = evaluate(o, g)
                recs.append(r)
                print(f"[{o['tag']}] {o['secs']:.0f}s acc={r['acc']:.3f} maj={r['acc_majority']:.3f} "
                      f"mcc={r['mcc']:.3f} trades={r['trades']} net(time,f1.5)={r['net_time_f1.5_s0']:.0f}",
                      flush=True)
                pd.DataFrame(recs).to_csv(os.path.join(a.out, 'summary.csv'), index=False)


if __name__ == '__main__':
    main()
