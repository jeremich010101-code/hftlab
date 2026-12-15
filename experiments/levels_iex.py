"""Which fixed number of book levels predicts the IEX mid best? One IEX DEEP day, regular hours, 1 s grid.

Label (3 class) at horizon H: rise if mid_{t+H} - mid_t > thr, fall if < -thr, else flat.
thr = 0 (any move) or a bps level. Features for N levels per side (missing level -> qty 0, dist NaN):
  per level: log1p qty bid/ask, distance from mid (cents); aggregate over 1..N: imbalance, distance-
  weighted imbalance, log total qty per side; plus spread. N = 0 means spread only (the reference).
CV: 5 contiguous time blocks; train rows within H s of the test block are purged (label overlap).
Metrics per fold, then mean: logloss skill vs train base rates (>0 = beats base rate), one-vs-rest AUC
for rise and fall, precision of top 5% P(rise) / P(fall) vs base rate.
Output: results/iex_levels/<SYM>_<date>_{base_rates,cv}.csv
Usage: python experiments/levels_iex.py D:/Ron-Workspace/Research/Trading/downloads 20261030
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
import lightgbm as lgb
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, '.')
from hft.iex import replay

warnings.filterwarnings('ignore')
LEVELS = [0, 1, 2, 3, 5, 10, 20, 40]
HORIZONS = [1, 5, 10, 30, 60, 300]
BASE_THR = [0, 0.5, 1, 2, 5, 8]                             # bps; 0 = any mid change
MODEL_THR = [0, 1]
K = 5
OUT = 'results/iex_levels'


def book_grid(root, date, s):
    up = pd.read_parquet(os.path.join(root, 'iex', 'book', f'{s}_{date}_updates.parquet'))
    d = pd.Timestamp(date)
    times = pd.date_range(d + pd.Timedelta('09:30:01'), d + pd.Timedelta('15:59:59'), freq='1s',
                          tz='America/New_York').tz_convert('UTC').tz_localize(None)
    bk = replay(up, times)
    bk = bk[(bk['size'] > 0) & (bk.level <= max(LEVELS))]
    px = bk.pivot_table(index='time', columns=['side', 'level'], values='price')
    qty = bk.pivot_table(index='time', columns=['side', 'level'], values='size').fillna(0)
    return px.reindex(times), qty.reindex(times).fillna(0)


def features(px, qty, n):
    bid1, ask1 = px[(1, 1)], px[(-1, 1)]
    mid = (bid1 + ask1) / 2
    f = {'spread_c': (ask1 - bid1) * 100}
    if n:
        bq = np.column_stack([qty.get((1, i), pd.Series(0, index=qty.index)) for i in range(1, n + 1)])
        aq = np.column_stack([qty.get((-1, i), pd.Series(0, index=qty.index)) for i in range(1, n + 1)])
        bd = np.column_stack([(mid - px[(1, i)]) * 100 if (1, i) in px else np.full(len(px), np.nan)
                              for i in range(1, n + 1)])
        ad = np.column_stack([(px[(-1, i)] - mid) * 100 if (-1, i) in px else np.full(len(px), np.nan)
                              for i in range(1, n + 1)])
        for i in range(n):
            f[f'bq{i + 1}'], f[f'aq{i + 1}'] = np.log1p(bq[:, i]), np.log1p(aq[:, i])
            f[f'bd{i + 1}'], f[f'ad{i + 1}'] = bd[:, i], ad[:, i]
        sb, sa = bq.sum(1), aq.sum(1)
        wb = np.nansum(bq / (1 + np.nan_to_num(bd, nan=1e9)), 1)
        wa = np.nansum(aq / (1 + np.nan_to_num(ad, nan=1e9)), 1)
        f['imb'] = (sb - sa) / np.maximum(sb + sa, 1)
        f['imb_w'] = (wb - wa) / np.maximum(wb + wa, 1e-9)
        f['log_bsum'], f['log_asum'] = np.log1p(sb), np.log1p(sa)
    return pd.DataFrame(f, index=px.index), mid


def labels(mid, H, thr_bps):
    fwd = mid.shift(-H) - mid
    tol = 1e-9 if thr_bps == 0 else thr_bps * 1e-4 * mid
    y = pd.Series(np.where(fwd > tol, 2, np.where(fwd < -tol, 0, 1)), index=mid.index)
    return y.where(fwd.notna())                             # 0 fall, 1 flat, 2 rise


def fold_eval(X, y, H, model, k):
    n = len(y)
    edges = np.linspace(0, n, K + 1).astype(int)
    a, b = edges[k], edges[k + 1]
    idx = np.arange(n)
    test = (idx >= a) & (idx < b)
    train = ~test & ((idx < a - H) | (idx >= b + H))
    tr, te = train & y.notna().values, test & y.notna().values
    ytr, yte = y.values[tr].astype(int), y.values[te].astype(int)
    classes = np.unique(ytr)
    prior = np.array([(ytr == c).mean() for c in classes])
    if model == 'lgb':
        m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.03, num_leaves=15, min_child_samples=100,
                               subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=1)
        m.fit(X.values[tr], ytr)
        p = m.predict_proba(X.values[te])
    else:
        Xf = X.fillna(X.max() * 2 + 1).fillna(0)            # missing level = very far away
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=500))
        m.fit(Xf.values[tr], ytr)
        p = m.predict_proba(Xf.values[te])
    p = np.clip(p, 1e-6, 1)
    p /= p.sum(1, keepdims=True)
    ll_m = log_loss(yte, p, labels=classes)
    ll_0 = log_loss(yte, np.tile(prior, (len(yte), 1)), labels=classes)
    r = {'skill': 1 - ll_m / ll_0}
    for c, name in ((2, 'rise'), (0, 'fall')):
        if c not in classes or len(np.unique(yte == c)) < 2:
            r[f'auc_{name}'] = r[f'prec5_{name}'] = r[f'base_{name}'] = np.nan
            continue
        pc = p[:, list(classes).index(c)]
        top = pc >= np.quantile(pc, 0.95)
        r[f'auc_{name}'] = roc_auc_score(yte == c, pc)
        r[f'prec5_{name}'] = (yte[top] == c).mean()
        r[f'base_{name}'] = (yte == c).mean()
    return r


def main(root, date, symbols='SPY,QQQ'):
    os.makedirs(OUT, exist_ok=True)
    for s in symbols.split(','):
        px, qty = book_grid(root, date, s)
        feats = {n: features(px, qty, n) for n in LEVELS}
        mid = feats[0][1]
        print(f'\n== {s} {date}: {len(mid):,} seconds, mid median {mid.median():.2f}, '
              f'1 cent = {0.01 / mid.median() * 1e4:.2f} bps', flush=True)

        rows = []
        for H in HORIZONS:
            for thr in BASE_THR:
                y = labels(mid, H, thr).dropna()
                rows.append(dict(H=H, thr_bps=thr, fall=(y == 0).mean(), flat=(y == 1).mean(), rise=(y == 2).mean()))
        br = pd.DataFrame(rows)
        br.to_csv(f'{OUT}/{s}_{date}_base_rates.csv', index=False)
        print(' base rates (share of seconds):')
        print(br.round(3).to_string(index=False), flush=True)

        jobs = [(n, H, thr, model, k) for thr in MODEL_THR for H in HORIZONS for n in LEVELS
                for model in ('logreg', 'lgb') for k in range(K)]
        ys = {(H, thr): labels(mid, H, thr) for H in HORIZONS for thr in MODEL_THR}
        res = Parallel(n_jobs=-1)(delayed(fold_eval)(feats[n][0], ys[(H, thr)], H, model, k)
                                  for n, H, thr, model, k in jobs)
        cv = pd.DataFrame([dict(levels=n, H=H, thr_bps=thr, model=model, fold=k, **r)
                           for (n, H, thr, model, k), r in zip(jobs, res)])
        cv.to_csv(f'{OUT}/{s}_{date}_cv.csv', index=False)
        g = cv.groupby(['thr_bps', 'H', 'model', 'levels'])
        summ = g.mean(numeric_only=True).drop(columns='fold')
        summ['skill_pos_folds'] = g['skill'].apply(lambda x: (x > 0).sum())
        for thr in MODEL_THR:
            for model in ('logreg', 'lgb'):
                t = summ.loc[(thr, slice(None), model)]
                print(f'\n {s} thr={thr} bps, {model}: logloss skill x1000 (mean of {K} folds) by levels')
                print((t['skill'].unstack('levels') * 1000).round(1).to_string())
                print(f' {s} thr={thr} bps, {model}: mean AUC (rise+fall)/2 by levels')
                print(((t['auc_rise'] + t['auc_fall']) / 2).unstack('levels').round(3).to_string(), flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
