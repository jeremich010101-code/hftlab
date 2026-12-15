"""Fall/flat test on xyz:SP500 (results/datasets/xyz_SP500_fall600.parquet).

Label (rule A): y_fall_X = 1 if the ask touches bid_T * (1 - X bps) within 10 min, X = 10/15/20/25.
Walk-forward by day: expanding train (first MIN_TRAIN days), test blocks of BLOCK days, no row of
a test day is ever in train. Training rows are subsampled to every 30 s (labels overlap anyway).
Rows whose window ends inside the next day are only used if that day is also in train (purge).

Models: logreg and LightGBM on all features; baseline = logreg on time + volatility only
(hour, weekday, us_hours, rv_*, lvol_*, ntr_*), to see what the book/flow adds beyond "it is a
volatile time". Signal = score above the train quantile (top 5% / 1% of the last 10 train days).

Trade = short at bid_T (taker), cover at the target if touched (taker at that ask), else at the ask
at T+10 min. Fees: xyz:SP500 is in Hyperliquid growth mode, tier-0 taker 0.9 bps per side
-> 1.8 bps round trip; slip = extra bps per side (0 / 0.5 / 1).
  per-signal net: every signal counted (overlapping trades)
  one-position:   take a signal only when flat; exit at the touch time or T+600 s
Usage: python -I experiments/test_xyz_fall.py
"""
import os
import sys
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')
DATA = 'results/datasets/xyz_SP500_fall600.parquet'
OUT = 'results/xyz_fall'
THRESH = (10, 15, 20, 25)
MIN_TRAIN, BLOCK, CAL_DAYS = 60, 15, 10
SUB = 6                          # every 6th 5 s row = 30 s
FEE = 0.9
SLIPS = (0.0, 0.5, 1.0)
TOPS = (0.05, 0.01)
H = 600
DROP = {'t', 'time_utc', 'day', 'mid', 'bid1', 'ask1', 'last_px'}
BASE = ['hour_sin', 'hour_cos', 'weekday', 'us_hours'] + [f'{p}_{w}' for p in ('rv', 'lvol', 'ntr')
                                                         for w in (10, 30, 60, 300, 900)]


def models():
    return {
        'base_lr': (BASE, lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))),
        'logreg': (None, lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))),
        'lgb': (None, lambda: lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=31,
                                                 min_child_samples=200, subsample=0.8, subsample_freq=1,
                                                 colsample_bytree=0.7, verbose=-1)),
    }


def one_position(t, sig, hit, tfirst, ret_bps):
    """Greedy: enter on a signal when flat, exit at the touch or after H s. Returns trade returns."""
    out, free = [], -np.inf
    for i in np.flatnonzero(sig):
        if t[i] < free:
            continue
        hold = tfirst[i] if hit[i] else H
        free = t[i] + hold * 1000
        out.append(ret_bps[i])
    return np.array(out)


def main():
    df = pd.read_parquet(DATA)
    df = df[df.y_gap == 0].reset_index(drop=True)
    feats = [c for c in df.columns if c not in DROP and not c.startswith('y_')]
    df[feats] = df[feats].fillna(0).astype(np.float32)
    days = np.array(sorted(df.day.unique()))
    print(f'{len(df):,} rows, {len(days)} days {days[0]}..{days[-1]}, {len(feats)} features', flush=True)
    di = pd.Series(np.arange(len(days)), index=days)[df.day].to_numpy()
    end_day = pd.to_datetime(df.t + H * 1000, unit='ms').dt.strftime('%Y-%m-%d').to_numpy()
    os.makedirs(OUT, exist_ok=True)

    preds = []
    for X in THRESH:
        y = df[f'y_fall_{X}'].to_numpy()
        for s in range(MIN_TRAIN, len(days), BLOCK):
            test_days = days[s:s + BLOCK]
            tr = (di < s) & (np.arange(len(df)) % SUB == 0) & (end_day <= days[s - 1])
            te = np.isin(df.day.to_numpy(), test_days)
            cal = tr & (di >= s - CAL_DAYS)
            for name, (cols, mk) in models().items():
                cols = cols or feats
                m = mk().fit(df.loc[tr, cols], y[tr])
                p_te = m.predict_proba(df.loc[te, cols])[:, 1]
                p_cal = m.predict_proba(df.loc[cal, cols])[:, 1]
                q = {top: np.quantile(p_cal, 1 - top) for top in TOPS}
                preds.append(pd.DataFrame({'X': X, 'model': name, 'fold': s, 'idx': np.flatnonzero(te),
                                           'p': p_te, **{f'thr_{top}': q[top] for top in TOPS}}))
            print(f'X={X} fold {s} train {tr.sum():,} pos {y[tr].mean():.3f} test {te.sum():,} '
                  f'pos {y[te].mean():.3f}', flush=True)
    P = pd.concat(preds, ignore_index=True)
    P.to_parquet(f'{OUT}/preds.parquet', index=False)

    rows = []
    t = df.t.to_numpy()
    for (X, name), g in P.groupby(['X', 'model']):
        i = g.idx.to_numpy()
        y = df[f'y_fall_{X}'].to_numpy()[i]
        hit = y == 1
        gross = np.where(hit, X, df.y_sexit.to_numpy()[i])
        tf = df[f'y_tfirst_{X}'].to_numpy()[i]
        fold_auc = g.assign(y=y).groupby('fold').apply(
            lambda d: roc_auc_score(d.y, d.p) if 0 < d.y.mean() < 1 else np.nan)
        r = {'X': X, 'model': name, 'n_test': len(i), 'base_rate': y.mean(),
             'auc': roc_auc_score(y, g.p), 'pr_auc': average_precision_score(y, g.p),
             'auc_fold_min': fold_auc.min(), 'auc_folds_gt_.5': f'{(fold_auc > .5).sum()}/{fold_auc.notna().sum()}',
             'always_gross': gross.mean()}
        for top in TOPS:
            sig = g.p.to_numpy() >= g[f'thr_{top}'].to_numpy()
            r[f'n_sig_{top}'] = sig.sum()
            r[f'prec_{top}'] = y[sig].mean() if sig.any() else np.nan
            r[f'gross_{top}'] = gross[sig].mean() if sig.any() else np.nan
            o = np.argsort(t[i], kind='stable')
            op = one_position(t[i][o], sig[o], hit[o], tf[o], gross[o])
            r[f'n_1pos_{top}'] = len(op)
            for sl in SLIPS:
                c = 2 * (FEE + sl)
                r[f'net_{top}_s{sl}'] = r[f'gross_{top}'] - c
                r[f'net1pos_{top}_s{sl}'] = op.mean() - c if len(op) else np.nan
                r[f'tot1pos_{top}_s{sl}'] = (op - c).sum()
        # break-even precision at the chosen top-5%: p*X + (1-p)*miss = cost
        sig = g.p.to_numpy() >= g['thr_0.05'].to_numpy()
        miss = gross[sig & ~hit].mean() if (sig & ~hit).any() else np.nan
        r['miss_avg_0.05'] = miss
        r['be_prec_0.05'] = (2 * FEE - miss) / (X - miss)
        rows.append(r)
    S = pd.DataFrame(rows)
    S.to_csv(f'{OUT}/summary.csv', index=False)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 40)
    show = ['X', 'model', 'base_rate', 'auc', 'auc_fold_min', 'auc_folds_gt_.5', 'pr_auc', 'n_sig_0.05',
            'prec_0.05', 'be_prec_0.05', 'gross_0.05', 'net_0.05_s0.0', 'net_0.05_s0.5', 'n_1pos_0.05',
            'net1pos_0.05_s0.0', 'tot1pos_0.05_s0.0', 'n_sig_0.01', 'prec_0.01', 'net_0.01_s0.0',
            'n_1pos_0.01', 'net1pos_0.01_s0.0']
    print(S[show].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
