"""Walk-forward test on results/datasets/QQQUSDT_us_H60_net8.parquet (see make_dataset.py).

Split by day (labels never cross a day: last window ends 21:00 UTC, next day's features start 12:30):
  fold k: train = days[:40 + 10k], test = days[40 + 10k : 50 + 10k]  -> 104 out-of-sample days.
Threshold: the model is first fit on train minus its last 10 days, scored on those 10 (validation);
the signal threshold = top-q quantile of validation scores (q = 5/10/20 %). Then refit on all train.

Trade (per side, taker in and out):
  enter at t (short sells Bid1_t, long buys Ask1_t), take profit at 16 bps gross (= the label),
  otherwise time exit at t + 60 min. Gross = 16 if label = 1 else the time-exit bps.
  net = gross - FEE_RT - 2 * slip  (slip bps per side, also applied to the TP fill).
Two accountings:
  per-signal : every signal minute counts (overlapping, measures signal quality)
  one-pos    : one position per side at a time, locked for the full 60 min (the dataset has no
               time-to-touch, so a TP'd position also blocks re-entry; conservative on trade count).
Baselines: always-in (every minute), random signals at the same rate (200 draws).
Usage: python experiments/test_qqq_h60.py
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.run_labels_models import m_lgb, m_logreg

DATA = 'results/datasets/QQQUSDT_us_H60_net8.parquet'
OUT = 'results/qqq_h60'
TP, FEE_RT, H_MIN = 16.0, 8.0, 60
SLIPS = (0.0, 0.5, 1.0, 2.0)
QS = (0.05, 0.10, 0.20)
FIRST, BLOCK = 40, 10
NON_FEAT = {'day', 'sec', 'minute_of_session', 'mid', 'time_utc', 'drop_bps', 'rise_bps',
            'short_exit_bps', 'long_exit_bps', 'y_fall', 'y_rise'}
SIDES = {'short': ('y_fall', 'short_exit_bps'), 'long': ('y_rise', 'long_exit_bps')}
MODELS = {'logreg': m_logreg, 'lgb': m_lgb}


def gross(y, exit_bps):
    return np.where(y == 1, TP, exit_bps)


def one_pos(minute, day, sig):
    """Indices taken when only one position per side is allowed (locked H_MIN minutes)."""
    take, free_at, cur = [], -1, None
    for i in np.flatnonzero(sig):
        if day[i] != cur:
            cur, free_at = day[i], -1
        if minute[i] >= free_at:
            take.append(i)
            free_at = minute[i] + H_MIN
    return np.array(take, dtype=int)


def section(title):
    print('\n' + '=' * 100 + '\n' + title + '\n' + '=' * 100)


def main():
    df = pd.read_parquet(DATA)
    feats = [c for c in df.columns if c not in NON_FEAT]
    days = np.array(sorted(df.day.unique()))
    os.makedirs(OUT, exist_ok=True)

    # ------------------------------------------------------------------ dataset & labels
    section('DATASET')
    print(f'{DATA}\nrows {len(df):,}  days {len(days)} ({days[0]} .. {days[-1]})  '
          f'{len(df) // len(days)} decisions/day (13:31..20:00 UTC, every minute)')
    print(f'features ({len(feats)}): {", ".join(feats)}')
    print(f'label window 60 min; TP / label threshold {TP:.0f} bps gross = {TP - FEE_RT:.0f} bps net '
          f'after {FEE_RT:.0f} bps round-trip fee')

    section('LABELS & IMBALANCE')
    yf, yr = df.y_fall.astype(bool), df.y_rise.astype(bool)
    print(f'y_fall=1 (short reaches +16 bps): {yf.mean():6.1%}   ({yf.sum():,} / {len(df):,})')
    print(f'y_rise=1 (long  reaches +16 bps): {yr.mean():6.1%}   ({yr.sum():,} / {len(df):,})')
    print(f'both {(yf & yr).mean():.1%}  only fall {(yf & ~yr).mean():.1%}  only rise {(~yf & yr).mean():.1%}  '
          f'neither {(~yf & ~yr).mean():.1%}')
    pdm = df.groupby('day')[['y_fall', 'y_rise']].mean()
    print('per-day positive rate (fall / rise): '
          + '  '.join(f'{q}: {pdm.y_fall.quantile(q):.0%} / {pdm.y_rise.quantile(q):.0%}'
                      for q in (0.0, 0.1, 0.5, 0.9, 1.0)))
    print(f'days with fall rate < 10%: {(pdm.y_fall < .1).sum()}, > 90%: {(pdm.y_fall > .9).sum()};  '
          f'rise < 10%: {(pdm.y_rise < .1).sum()}, > 90%: {(pdm.y_rise > .9).sum()}')
    hr = df.assign(hour=df.time_utc.dt.hour).groupby('hour')[['y_fall', 'y_rise']].mean()
    print('by UTC hour (fall / rise): ' + '  '.join(f'{h}h {r.y_fall:.0%}/{r.y_rise:.0%}' for h, r in hr.iterrows()))
    print('outcome distribution (bps):')
    print(df[['drop_bps', 'rise_bps', 'short_exit_bps', 'long_exit_bps']]
          .describe(percentiles=[.1, .25, .5, .75, .9]).T.round(1).to_string())
    for s, (y, ex) in SIDES.items():
        miss = df.loc[df[y] == 0, ex]
        print(f'{s}: time-exit gross when TP missed: mean {miss.mean():.1f}  median {miss.median():.1f} bps -> '
              f'break-even hit rate at 0 slip = {(FEE_RT - miss.mean()) / (TP - miss.mean()):.1%}')

    # ------------------------------------------------------------------ walk-forward
    folds = [(days[:i], days[i:i + BLOCK]) for i in range(FIRST, len(days), BLOCK)]
    section(f'WALK-FORWARD: {len(folds)} folds, test days {folds[0][1][0]} .. {folds[-1][1][-1]} '
            f'({sum(len(t) for _, t in folds)} days)')
    pred = {(m, s): np.full(len(df), np.nan) for m in MODELS for s in SIDES}
    thr = {(m, s, q): np.full(len(df), np.nan) for m in MODELS for s in SIDES for q in QS}
    fold_rows, imp = [], []
    X_all = df[feats].to_numpy(np.float32)
    for k, (tr_days, te_days) in enumerate(folds):
        tr, te = df.day.isin(tr_days).to_numpy(), df.day.isin(te_days).to_numpy()
        fit_d, val_d = tr_days[:-BLOCK], tr_days[-BLOCK:]
        fi, va = df.day.isin(fit_d).to_numpy(), df.day.isin(val_d).to_numpy()
        for s, (y, _) in SIDES.items():
            Y = df[y].to_numpy()
            for m, mk in MODELS.items():
                pv = mk().fit(X_all[fi], Y[fi]).predict_proba(X_all[va])[:, 1]
                model = mk().fit(X_all[tr], Y[tr])
                p = model.predict_proba(X_all[te])[:, 1]
                pred[m, s][te] = p
                for q in QS:
                    thr[m, s, q][te] = np.quantile(pv, 1 - q)
                fold_rows.append(dict(fold=k, model=m, side=s, train_days=len(tr_days), test_from=te_days[0],
                                      test_to=te_days[-1], n_train=int(tr.sum()), n_test=int(te.sum()),
                                      pos_train=Y[tr].mean(), pos_test=Y[te].mean(),
                                      auc=roc_auc_score(Y[te], p) if 0 < Y[te].mean() < 1 else np.nan,
                                      prauc=average_precision_score(Y[te], p)))
                if m == 'lgb':
                    imp.append(pd.Series(model.booster_.feature_importance('gain'), feats, name=f'{s}_{k}'))
        print(f'fold {k:2d}: train {len(tr_days):3d} d ({tr.sum():6,} rows)  test {te_days[0]}..{te_days[-1]}  '
              f'pos test fall {df.y_fall[te].mean():.0%} rise {df.y_rise[te].mean():.0%}', flush=True)
    fr = pd.DataFrame(fold_rows)
    fr.to_csv(f'{OUT}/folds.csv', index=False)

    oos = ~np.isnan(pred['lgb', 'short'])
    d = df[oos].reset_index(drop=True)
    section('CLASSIFICATION (out-of-sample, pooled)')
    print(f'test rows {len(d):,}; base rate fall {d.y_fall.mean():.1%} rise {d.y_rise.mean():.1%}')
    cls = []
    for (m, s), p in pred.items():
        y = d[SIDES[s][0]].to_numpy()
        p = p[oos]
        f_ = fr[(fr.model == m) & (fr.side == s)]
        row = dict(model=m, side=s, base=y.mean(), auc=roc_auc_score(y, p), prauc=average_precision_score(y, p),
                   auc_fold_med=f_.auc.median(), auc_fold_min=f_.auc.min(),
                   folds_auc_gt_05=f'{(f_.auc > .5).sum()}/{len(f_)}')
        for q in QS:
            sig = p >= thr[m, s, q][oos]
            row[f'rate@{q:.0%}'] = sig.mean()
            row[f'prec@{q:.0%}'] = y[sig].mean() if sig.any() else np.nan
            row[f'rec@{q:.0%}'] = (y & sig).sum() / max(y.sum(), 1)
        cls.append(row)
    cls = pd.DataFrame(cls)
    cls.to_csv(f'{OUT}/classification.csv', index=False)
    print(cls.round(3).to_string(index=False))
    print('(rate@q = share of test minutes signalled with the validation threshold; prec = hit rate of signals)')

    section('TOP FEATURES (LightGBM gain, mean over folds, % of total)')
    im = pd.concat(imp, axis=1)
    for s in SIDES:
        g = im[[c for c in im if c.startswith(s)]].mean(axis=1)
        print(f'{s}: ' + ', '.join(f'{k} {v:.0%}' for k, v in (g / g.sum()).sort_values(ascending=False)[:10].items()))

    # ------------------------------------------------------------------ PnL
    section(f'PnL (bps per trade, net of {FEE_RT:.0f} bps round-trip fee and 2 x slippage)')
    rng = np.random.default_rng(0)
    minute, day = d.minute_of_session.to_numpy(), d.day.to_numpy()
    rows, daily = [], {}
    for s, (yc, ex) in SIDES.items():
        y, g = d[yc].to_numpy(), gross(d[yc].to_numpy(), d[ex].to_numpy())
        cands = {('always', '-'): np.ones(len(d), bool)}
        for m in MODELS:
            for q in QS:
                cands[m, f'{q:.0%}'] = pred[m, s][oos] >= thr[m, s, q][oos]
        for (m, q), sig in cands.items():
            take = one_pos(minute, day, sig)
            rnd = [g[rng.random(len(d)) < sig.mean()].mean() for _ in range(200)]
            for slip in SLIPS:
                cost = FEE_RT + 2 * slip
                ps, po = g[sig] - cost, g[take] - cost
                dd = pd.Series(po, index=day[take]).groupby(level=0).sum().reindex(np.unique(day), fill_value=0)
                cum = dd.cumsum()
                rows.append(dict(side=s, model=m, top=q, slip_side=slip, signals=int(sig.sum()),
                                 hit_signal=y[sig].mean(), net_signal=ps.mean(),
                                 rand_net_signal=np.mean(rnd) - cost,
                                 rand_p=np.mean(np.array(rnd) >= g[sig].mean()),
                                 trades=len(take), trades_day=len(take) / len(dd), hit_trade=y[take].mean(),
                                 net_trade=po.mean(), total_bps=po.sum(),
                                 day_t=dd.mean() / dd.std() * np.sqrt(len(dd)) if dd.std() > 0 else np.nan,
                                 pos_days=(dd > 0).mean(), max_dd=(cum - cum.cummax()).min()))
                daily[s, m, q, slip] = dd
    pnl = pd.DataFrame(rows)
    pnl.to_csv(f'{OUT}/pnl.csv', index=False)
    pd.DataFrame({f'{a}_{b}_{c}_slip{e}': v for (a, b, c, e), v in daily.items()}).to_csv(f'{OUT}/daily_pnl.csv')
    cols = ['side', 'model', 'top', 'slip_side', 'signals', 'hit_signal', 'net_signal', 'rand_net_signal',
            'rand_p', 'trades', 'trades_day', 'hit_trade', 'net_trade', 'total_bps', 'day_t', 'pos_days', 'max_dd']
    with pd.option_context('display.width', 250):
        for slip in SLIPS:
            print(f'\n--- slippage {slip} bps/side (total cost {FEE_RT + 2 * slip:.0f} bps RT) ---')
            print(pnl[pnl.slip_side == slip][cols].round(3).to_string(index=False))
    print('\nnet_signal: mean over every signal minute (overlapping); rand_*: same-rate random signals; '
          'rand_p: share of random draws >= model gross.\none-pos: trades / hit_trade / net_trade / total_bps '
          '/ day_t (t-stat of daily PnL) / pos_days / max_dd (bps).')
    print(f'\nwritten to {OUT}/ (folds.csv, classification.csv, pnl.csv, daily_pnl.csv)')


if __name__ == '__main__':
    main()
