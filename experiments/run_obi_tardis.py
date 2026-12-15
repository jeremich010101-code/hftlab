"""Do the original repo's book factors (rise ratio, depth ratio, OBI on L1-L3) carry signal?

Data: Tardis free days with the real 25-level Binance-futures book (weekday US hours only).
Leave-one-day-out CV (train on the other days, test on the held-out day), decision every 10 s.
Feature sets:
  orig   : the repo's 64 factors (hft/features.original_features)
  book   : orig + short-horizon book features (micro-price, OBI moving averages, OFI)
  coarse : the Binance-archive features used so far (trades + 30 s +-0.2..2 % depth bands)
Targets:
  orig_H  : original label (ask later drops below today's bid within H)
  drop_H  : 0.1 % drop label (user's label, used in the Binance runs)
  up_H    : mid return over H > 0 (pure direction)
Also: per-feature Spearman IC with the forward mid return (direction signal, per day then averaged).
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hft import binance, tardis
from hft.features import original_features, short_features
from hft.labels import drop_label

ROOT = 'D:/Ron-Workspace/Research/Trading/downloads'
DAYS = ['2026-05-01', '2026-06-01', '2026-07-01', '2026-09-01', '2026-10-01']     # 08-01 is a Saturday
STEP = 10
HS = (60, 300, 900)


def lgb():
    import lightgbm
    return lightgbm.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=200,
                                   subsample=0.5, subsample_freq=1, colsample_bytree=0.7, reg_lambda=10.0,
                                   class_weight='balanced', verbose=-1, n_jobs=8)


def load(symbol):
    out = {}
    for d in DAYS:
        g = tardis.build_day(ROOT, symbol, d)
        fo = original_features(g)
        fs = short_features(g.assign(signed_vol=0.0, volume=0.0)).drop(
            columns=[c for c in short_features(g.head(5).assign(signed_vol=0.0, volume=0.0)).columns
                     if c.startswith(('tfi_', 'vol_'))])
        fs['tod'] = (g.sec - binance.US_OPEN) / 3600.0
        bg = binance.build_day(ROOT, symbol, d)
        fc = binance.features(bg)
        F = {'orig': fo, 'book': pd.concat([fo, fs.add_prefix('s_')], axis=1), 'coarse': fc}
        F['coarse+book'] = pd.concat([fc, F['book']], axis=1)
        Y = {}
        mid = g.mid.to_numpy()
        for H in HS:
            Y[f'orig_{H}'] = tardis.original_label(g, H)
            Y[f'drop_{H}'] = drop_label(g, H, 0.001)
            r = np.r_[mid[H:] / mid[:-H] - 1, np.full(H, np.nan)]
            Y[f'up_{H}'] = np.where(np.isnan(r), np.nan, (r > 0).astype(float))
            Y[f'ret_{H}'] = r
        out[d] = (g, F, Y)
        print(f'  {symbol} {d}: {len(g)} s, quote changes/s {(g.mid.diff() != 0).mean():.2f}', flush=True)
    return out


def main():
    rows = []
    ics = []
    for sym in ('SPYUSDT', 'QQQUSDT'):
        D = load(sym)
        for tgt in [f'{k}_{H}' for H in HS for k in ('orig', 'drop', 'up')]:
            for fs in ('orig', 'book', 'coarse', 'coarse+book'):
                ys, ps = [], []
                aucs = []
                for test in DAYS:
                    X, y = [], []
                    for d in DAYS:
                        if d == test:
                            continue
                        g, F, Y = D[d]
                        r = np.arange(0, len(g), STEP); r = r[~np.isnan(Y[tgt][r])]
                        X.append(F[fs].values[r]); y.append(Y[tgt][r])
                    X, y = np.vstack(X), np.concatenate(y)
                    g, F, Y = D[test]
                    r = np.arange(0, len(g), STEP); r = r[~np.isnan(Y[tgt][r])]
                    yt = Y[tgt][r]
                    if len(np.unique(y)) < 2 or len(np.unique(yt)) < 2:
                        continue
                    p = lgb().fit(X, y).predict_proba(F[fs].values[r])[:, 1]
                    ys.append(yt); ps.append(p); aucs.append(roc_auc_score(yt, p))
                y, p = np.concatenate(ys), np.concatenate(ps)
                top = p >= np.quantile(p, 0.95)
                rows.append({'sym': sym[:3], 'target': tgt, 'features': fs, 'base': y.mean(),
                             'auc_pooled': roc_auc_score(y, p), 'auc_day_mean': np.mean(aucs),
                             'auc_day_min': np.min(aucs), 'ap': average_precision_score(y, p),
                             'prec_top5': y[top].mean(), 'rec_top5': y[top].sum() / y.sum()})
                x = rows[-1]
                print(f"{sym[:3]} {tgt:9s} {fs:11s} base={x['base']:.3f} auc={x['auc_pooled']:.3f} "
                      f"(days {x['auc_day_mean']:.3f}, min {x['auc_day_min']:.3f}) ap={x['ap']:.3f} "
                      f"prec5%={x['prec_top5']:.3f} rec5%={x['rec_top5']:.3f}", flush=True)
        # univariate direction IC: feature at t vs mid return over (t, t+H]
        for H in HS:
            for d in DAYS:
                g, F, Y = D[d]
                r = np.arange(0, len(g), STEP); r = r[~np.isnan(Y[f'ret_{H}'][r])]
                Fa = F['coarse+book'].loc[:, ~F['coarse+book'].columns.duplicated()]
                for c in Fa.columns:
                    v = Fa[c].values[r]
                    if np.nanstd(v) == 0:
                        continue
                    ics.append({'sym': sym[:3], 'H': H, 'day': d, 'feature': c,
                                'ic': spearmanr(v, Y[f'ret_{H}'][r]).correlation})
    os.makedirs('results/obi_tardis', exist_ok=True)
    pd.DataFrame(rows).to_csv('results/obi_tardis/models.csv', index=False)
    ic = pd.DataFrame(ics)
    ic.to_csv('results/obi_tardis/ic_per_day.csv', index=False)
    s = ic.groupby(['sym', 'H', 'feature']).ic.agg(['mean', 'std', 'count'])
    s['t'] = s['mean'] / (s['std'] / np.sqrt(s['count']))
    s['same_sign_days'] = ic.groupby(['sym', 'H', 'feature']).ic.apply(lambda x: max((x > 0).sum(), (x < 0).sum()))
    s.to_csv('results/obi_tardis/ic_summary.csv')
    pd.set_option('display.width', 200)
    for (sym, H), x in s.groupby(level=[0, 1]):
        print(f'\n== {sym} H={H}: top |IC| features (mean over {len(DAYS)} days)')
        print(x.reindex(x['mean'].abs().sort_values(ascending=False).index).head(12).round(3).to_string())


if __name__ == '__main__':
    main()
