"""Fall + rise models on xyz:SP500 and the combined direction rule.

Same data, walk-forward and models as test_xyz_fall.py, now for both labels:
  y_fall_X = ask touches bid_T * (1 - X bps) within 10 min    (short)
  y_rise_X = bid touches ask_T * (1 + X bps) within 10 min    (long)
Combined rules, per model and X (thresholds from the last 10 train days, top 5% / 1%):
  short if fall fires and rise does not; long if rise fires and fall does not
Direction check (volatility-neutral): among test rows where exactly one of the two targets is hit,
AUC of logit(p_fall) - logit(p_rise) for "it was the fall". 0.5 = no direction skill; the
time+vol baseline should sit there, so anything the full models add above it is direction.
PnL: taker both sides, 0.9 bps/side fee + slip; target hit -> +X, else time exit at T+600 s.
One position: across both sides, enter only when flat.
Usage: python -I experiments/test_xyz_dir.py
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, '.')
from experiments.test_xyz_fall import (BLOCK, CAL_DAYS, DROP, FEE, H, MIN_TRAIN, SLIPS, SUB, THRESH,
                                       TOPS, models)

warnings.filterwarnings('ignore')
DATA = 'results/datasets/xyz_SP500_fall600.parquet'
OUT = 'results/xyz_dir'
EPS = 1e-6


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def predict(df, feats, di, end_day, days):
    out = []
    for X in THRESH:
        for side in ('fall', 'rise'):
            y = df[f'y_{side}_{X}'].to_numpy()
            for s in range(MIN_TRAIN, len(days), BLOCK):
                tr = (di < s) & (np.arange(len(df)) % SUB == 0) & (end_day <= days[s - 1])
                te = np.isin(df.day.to_numpy(), days[s:s + BLOCK])
                cal = tr & (di >= s - CAL_DAYS)
                for name, (cols, mk) in models().items():
                    cols = cols or feats
                    m = mk().fit(df.loc[tr, cols], y[tr])
                    p_cal = m.predict_proba(df.loc[cal, cols])[:, 1]
                    out.append(pd.DataFrame({
                        'X': X, 'side': side, 'model': name, 'fold': s, 'idx': np.flatnonzero(te),
                        'p': m.predict_proba(df.loc[te, cols])[:, 1],
                        **{f'thr_{top}': np.quantile(p_cal, 1 - top) for top in TOPS}}))
                print(f'X={X} {side} fold {s} done', flush=True)
    return pd.concat(out, ignore_index=True)


def one_position(t, side, hold_s, ret):
    """side: +1 long, -1 short, 0 none. Greedy, one position at a time."""
    out, free = [], -np.inf
    for i in np.flatnonzero(side != 0):
        if t[i] < free:
            continue
        free = t[i] + hold_s[i] * 1000
        out.append(ret[i])
    return np.array(out)


def main():
    df = pd.read_parquet(DATA)
    df = df[df.y_gap == 0].reset_index(drop=True)
    feats = [c for c in df.columns if c not in DROP and not c.startswith('y_')]
    df[feats] = df[feats].fillna(0).astype(np.float32)
    days = np.array(sorted(df.day.unique()))
    di = pd.Series(np.arange(len(days)), index=days)[df.day].to_numpy()
    end_day = pd.to_datetime(df.t + H * 1000, unit='ms').dt.strftime('%Y-%m-%d').to_numpy()
    os.makedirs(OUT, exist_ok=True)
    path = f'{OUT}/preds.parquet'
    if os.path.exists(path):
        P = pd.read_parquet(path)
    else:
        P = predict(df, feats, di, end_day, days)
        P.to_parquet(path, index=False)

    t = df.t.to_numpy()
    rows = []
    for (X, name), g in P.groupby(['X', 'model']):
        f = g[g.side == 'fall'].set_index('idx')
        r_ = g[g.side == 'rise'].set_index('idx').reindex(f.index)
        i = f.index.to_numpy()
        yf, yr = df[f'y_fall_{X}'].to_numpy()[i], df[f'y_rise_{X}'].to_numpy()[i]
        short_ret = np.where(yf == 1, X, df.y_sexit.to_numpy()[i])
        long_ret = np.where(yr == 1, X, df.y_lexit.to_numpy()[i])
        hold_s = np.where(yf == 1, df[f'y_tfirst_{X}'].to_numpy()[i], H)
        hold_l = np.where(yr == 1, df[f'y_tfirst_rise_{X}'].to_numpy()[i], H)
        pf, pr = f.p.to_numpy(), r_.p.to_numpy()
        one = (yf ^ yr) == 1
        dscore = logit(pf) - logit(pr)
        dir_auc = roc_auc_score(yf[one], dscore[one])
        fold = f.fold.to_numpy()
        fold_dir = pd.Series({k: roc_auc_score(yf[one & (fold == k)], dscore[one & (fold == k)])
                              for k in np.unique(fold)})
        r = {'X': X, 'model': name, 'auc_fall': roc_auc_score(yf, pf), 'auc_rise': roc_auc_score(yr, pr),
             'pr_fall': average_precision_score(yf, pf), 'pr_rise': average_precision_score(yr, pr),
             'n_one_side': one.sum(), 'dir_auc': dir_auc, 'dir_auc_fold_min': fold_dir.min(),
             'dir_folds_gt_.5': f'{(fold_dir > .5).sum()}/{len(fold_dir)}'}
        for top in TOPS:
            sf, sr = pf >= f[f'thr_{top}'].to_numpy(), pr >= r_[f'thr_{top}'].to_numpy()
            side = np.where(sf & ~sr, -1, np.where(sr & ~sf, 1, 0))
            ret = np.where(side < 0, short_ret, long_ret)
            hold = np.where(side < 0, hold_s, hold_l)
            m = side != 0
            r[f'n_short_{top}'], r[f'n_long_{top}'] = (side < 0).sum(), (side > 0).sum()
            r[f'n_both_{top}'] = (sf & sr).sum()
            r[f'hit_short_{top}'] = yf[side < 0].mean()
            r[f'hit_long_{top}'] = yr[side > 0].mean()
            r[f'gross_short_{top}'] = short_ret[side < 0].mean()
            r[f'gross_long_{top}'] = long_ret[side > 0].mean()
            r[f'gross_{top}'] = ret[m].mean()
            o = np.argsort(t[i], kind='stable')
            op = one_position(t[i][o], side[o], hold[o], ret[o])
            r[f'n_1pos_{top}'] = len(op)
            for sl in SLIPS:
                c = 2 * (FEE + sl)
                r[f'net_{top}_s{sl}'] = r[f'gross_{top}'] - c
                r[f'net1pos_{top}_s{sl}'] = op.mean() - c if len(op) else np.nan
                r[f'tot1pos_{top}_s{sl}'] = (op - c).sum()
        rows.append(r)
    S = pd.DataFrame(rows)
    S.to_csv(f'{OUT}/summary.csv', index=False)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 40)
    print(S[['X', 'model', 'auc_fall', 'auc_rise', 'n_one_side', 'dir_auc', 'dir_auc_fold_min',
             'dir_folds_gt_.5']].round(3).to_string(index=False))
    for top in TOPS:
        print(f'\n--- top {top:.0%} ---')
        print(S[['X', 'model', f'n_short_{top}', f'n_long_{top}', f'n_both_{top}', f'hit_short_{top}',
                 f'hit_long_{top}', f'gross_short_{top}', f'gross_long_{top}', f'net_{top}_s0.0',
                 f'n_1pos_{top}', f'net1pos_{top}_s0.0', f'tot1pos_{top}_s0.0']].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
