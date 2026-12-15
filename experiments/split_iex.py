"""Fall and rise models on one IEX DEEP day with a fixed chronological train / val / test split.
One model per symbol and side (SPY and QQQ are fit separately).

Labels : fall y_t = 1 if min IEX best ask over (t, t+600 s] <= best bid_t * (1 - 8 bps), else 0.
         rise y_t = 1 if max IEX best bid over (t, t+600 s] >= best ask_t * (1 + 8 bps), else 0.
Split  : regular hours, 1 s grid. train = first 60 %, val = next 20 %, test = the rest, with a
         600 s gap before val and before test (labels of the rows just before a boundary would
         otherwise use prices inside the next set). Rows without a full 600 s label are dropped.
Models : the repo's 5 models / grids (hft.walkforward.ORIG_MODELS), each grid point fit on train.
         The (levels, model, params) with the best val accuracy is refit on train only and scored
         once on test. Every config's test score is saved for reference, but only the val choice
         is the result.
Trading: on every 10th test row. Fall model 1 -> short at bid, rise model 1 -> long at ask; exit at
         the 8 bps target (resting limit) or at market after 600 s. Combined rule: short if fall=1
         and rise=0, long if rise=1 and fall=0, else no trade. Gross bps, and net at 8 bps round trip.
Output : results/iex_split/<SYM>_<date>_<side>_{configs,chosen}.csv, <SYM>_<date>_combined.csv
Resume : each finished symbol/side is cached in <SYM>_<date>_<side>.pkl; rerun skips it.
Usage  : python experiments/split_iex.py D:/Ron-Workspace/Research/Trading/downloads 20261030
"""
import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import ParameterGrid

sys.path.insert(0, '.')
from experiments.levels_iex import features
from experiments.rolling_iex import H, THETA, grid
from hft.backtest import simulate_bps, summarize
from hft.evaluate import clf_metrics, known_label_baseline
from hft.labels import _future_windows, drop_label
from hft.walkforward import ORIG_MODELS

warnings.filterwarnings('ignore')
LEVELS = [1, 3, 5, 10]
FRAC = (0.6, 0.2)
STEP = 10
OUT = 'results/iex_split'


def rise_label(g, H, theta):
    w = _future_windows(g.max_bid.to_numpy(), H)
    y = (np.nanmax(w, axis=1) >= g.ask1.to_numpy() * (1 + theta)).astype(float)
    y[len(g) - H:] = np.nan
    return y


def split_rows(n, y):
    a = int(n * FRAC[0])
    b = a + H + int(n * FRAC[1])
    ok = np.isfinite(y)
    idx = np.arange(n)
    return {'train': idx[(idx < a) & ok], 'val': idx[(idx >= a + H) & (idx < b) & ok],
            'test': idx[(idx >= b + H) & ok]}


def score(est, X):
    if hasattr(est, 'predict_proba'):
        return est.predict_proba(X)[:, 1]
    return est.decision_function(X)


def metrics(y, pred, s):
    m = clf_metrics(y, pred.astype(float))
    tp = ((pred == 1) & (y == 1)).sum()
    m['precision'] = tp / max((pred == 1).sum(), 1)
    m['recall'] = tp / max((y == 1).sum(), 1)
    m['auc'] = roc_auc_score(y, s) if len(np.unique(y)) > 1 else np.nan
    return m


def fit_one(X, y, sp, n, name, params):
    est = clone(ORIG_MODELS[name][0]).set_params(**params)
    tr = sp['train']
    est.fit(X[tr], y[tr].astype(int))
    out = {'levels': n, 'model': name, 'params': str(params)}
    for part in ('val', 'test'):
        r = sp[part]
        pred = est.predict(X[r])
        m = metrics(y[r].astype(int), pred, score(est, X[r]))
        out.update({f'{part}_{k}': v for k, v in m.items()})
    out['_test_pred'] = est.predict(X[sp['test']])
    return out


def run_trades(g, rows, side):
    return simulate_bps(g, rows, side, H, THETA, 'tp', taker_bps=4, maker_bps=4, tick=0.01)


def trades(g, rows, pred, side):
    dec = rows[::STEP]
    sig = dec[pred[::STEP] == 1]
    r = {}
    for name, sel in (('model', sig), ('always', dec)):
        s = summarize(run_trades(g, sel, side))
        r[f'{name}_trades'] = s['trades']
        r[f'{name}_gross_bps'] = s['gross_per_trade']
        r[f'{name}_net_bps'] = s['net_per_trade']
        r[f'{name}_hit'] = s['hit_rate']
    return r


def fit_side(g, px, qty, y, s, date, side):
    sp = split_rows(len(g), y)
    print(f'\n== {s} {date} {side}', flush=True)
    for part, r in sp.items():
        print(f' {part:5s}: rows {r[0]:>6,}-{r[-1]:>6,} ({len(r):,}), base rate {y[r].mean():.3f}')
    jobs = []
    for n in LEVELS:
        X = features(px, qty, n)[0].reset_index(drop=True)
        X = X.fillna(X.max() * 2 + 1).fillna(0).values.astype(np.float32)
        for name, (_, grd) in ORIG_MODELS.items():
            for params in ParameterGrid(grd):
                jobs.append((X, n, name, params))
    cache = f'{OUT}/{s}_{date}_{side}.pkl'
    if os.path.exists(cache):
        res = pickle.load(open(cache, 'rb'))
        print(' (cached)', flush=True)
    else:
        res = Parallel(n_jobs=-1)(delayed(fit_one)(X, y, sp, n, name, p) for X, n, name, p in jobs)
        pickle.dump(res, open(cache, 'wb'))
    cfg = pd.DataFrame([{k: v for k, v in r.items() if k != '_test_pred'} for r in res])
    cfg.to_csv(f'{OUT}/{s}_{date}_{side}_configs.csv', index=False)

    c = res[int(cfg['val_acc'].idxmax())]
    te = sp['test']
    yt = y[te].astype(int)
    row = {k: v for k, v in c.items() if not k.startswith('_')}
    row['test_acc_majority_train'] = (yt == float(np.round(y[sp['train']].mean()))).mean()
    kb = clf_metrics(y[te], known_label_baseline(y, te, H))
    row['test_acc_known_last'], row['test_mcc_known_last'] = kb['acc'], kb['mcc']
    sd = -1 if side == 'fall' else 1
    row.update(trades(g, te, c['_test_pred'], sd))
    pd.DataFrame([row]).to_csv(f'{OUT}/{s}_{date}_{side}_chosen.csv', index=False)

    print(' val accuracy by levels x model (best params):')
    print(cfg.groupby(['levels', 'model'])['val_acc'].max().unstack().round(3).to_string())
    print(f" chosen on val: levels {c['levels']}, {c['model']} {c['params']} (val acc {c['val_acc']:.3f})")
    print(f" TEST: acc {c['test_acc']:.3f} | majority-of-train {row['test_acc_majority_train']:.3f} | "
          f"last known label {row['test_acc_known_last']:.3f}")
    print(f"       bal acc {c['test_bal_acc']:.3f}, precision {c['test_precision']:.3f} "
          f"(base {yt.mean():.3f}), recall {c['test_recall']:.3f}, MCC {c['test_mcc']:.3f}, "
          f"AUC {c['test_auc']:.3f}, predicted-1 rate {c['test_pred_pos_rate']:.3f}")
    word = 'shorts' if sd < 0 else 'longs'
    for k in ('model', 'always'):
        print(f"       {k}: {row[f'{k}_trades']} {word}, hit {row[f'{k}_hit']:.3f}, gross "
              f"{row[f'{k}_gross_bps']:.2f} bps, net {row[f'{k}_net_bps']:.2f} bps (8 bps RT)", flush=True)
    return te, c['_test_pred']


def main(root, date, symbols='SPY,QQQ'):
    os.makedirs(OUT, exist_ok=True)
    for s in symbols.split(','):
        g, px, qty = grid(root, date, s)
        te, p_fall = fit_side(g, px, qty, drop_label(g, H, THETA), s, date, 'fall')
        te2, p_rise = fit_side(g, px, qty, rise_label(g, H, THETA), s, date, 'rise')
        assert np.array_equal(te, te2)
        dec, pf, pr = te[::STEP], p_fall[::STEP], p_rise[::STEP]
        short, long_ = dec[(pf == 1) & (pr == 0)], dec[(pr == 1) & (pf == 0)]
        net = np.r_[run_trades(g, short, -1)['net'], run_trades(g, long_, 1)['net']]
        gross = np.r_[run_trades(g, short, -1)['gross'], run_trades(g, long_, 1)['gross']]
        both = ((pf == 1) & (pr == 1)).mean()
        row = dict(decisions=len(dec), shorts=len(short), longs=len(long_), both_flag_share=both,
                   gross_bps=gross.mean() if len(net) else np.nan, net_bps=net.mean() if len(net) else np.nan,
                   hit=(net > 0).mean() if len(net) else np.nan, net_total_bps=net.sum())
        pd.DataFrame([row]).to_csv(f'{OUT}/{s}_{date}_combined.csv', index=False)
        print(f"\n== {s} combined long/short on test: {len(dec)} decisions, {len(short)} shorts, "
              f"{len(long_)} longs, both models 1 in {both:.1%}; per trade gross {row['gross_bps']:.2f} bps, "
              f"net {row['net_bps']:.2f} bps, hit {row['hit']:.3f}, total net {row['net_total_bps']:.0f} bps",
              flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
