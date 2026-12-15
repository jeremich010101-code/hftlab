"""Take-profit / stop levels on the QQQUSDT US-hours 60 min dataset, chosen on DEV days only.

Rows and features = results/datasets/QQQUSDT_us_H60_net8.parquet (one decision per minute).
For each bracket (TP in TPS bps, stop in {none, 1 x TP, 0.5 x TP}, time exit at 60 min) and side,
the label is y = 1 if the TP fills before the stop and before 60 min (hft.outcomes.bracket on the
per-second path; TP and stop in the same second = stop). Fees: taker in and out (8 bps RT);
slippage per side on top, on every fill.

Steps
 1. base rates on all 144 days: positive rate, mean win / loss, break-even hit rate, always-in net.
 2. walk-forward (train days[:i], test days[i:i+10], threshold = top-q of scores on the last 10
    train days). DEV = test days 40..79, HOLD-OUT = test days 80..143.
 3. selection on DEV only: max one-position net per trade at 1 bps/side slip, >= 40 trades.
    The selected config is then reported on HOLD-OUT. (Days 40..143 were already seen for TP16 / no
    stop in test_qqq_h60.py, so the hold-out is clean for the new configs only.)
Usage: python experiments/test_qqq_brackets.py D:/Ron-Workspace/Research/Trading/downloads
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.run_labels_models import m_lgb, m_logreg
from experiments.test_qqq_h60 import NON_FEAT
from hft.binance import US_CLOSE, US_OPEN, build_day
from hft.outcomes import bracket

DATA = 'results/datasets/QQQUSDT_us_H60_net8.parquet'
OUT = 'results/qqq_brackets'
SYMBOL, H, PAD, STEP = 'QQQUSDT', 3600, 3600, 60
TPS = (10, 12, 16, 20, 25)
SLS = (('none', None), ('1x', 1.0), ('0.5x', 0.5))
FEE_RT = 8.0
SLIPS = (0.0, 1.0, 2.0)
SEL_SLIP, MIN_TRADES = 1.0, 40
QS = (0.05, 0.10, 0.20)
FIRST, BLOCK, DEV_END = 40, 10, 80
MODELS = {'logreg': m_logreg, 'lgb': m_lgb}
SIDES = {'short': -1, 'long': 1}


def configs():
    return [(tp, sl) for tp in TPS for sl, _ in SLS]


def name(tp, sl, side):
    return f'{side}_tp{tp}_sl{sl}'


def build_outcomes(root, df):
    """Per row and bracket: label, gross bps, exit minute (relative to the session open)."""
    path = f'{OUT}/outcomes.parquet'
    if os.path.exists(path):
        return pd.read_parquet(path)
    t = np.arange(PAD + STEP - 1, PAD + (US_CLOSE - US_OPEN), STEP)
    parts = []
    for day in sorted(df.day.unique()):
        g = build_day(root, SYMBOL, day, start=US_OPEN - PAD, end=US_CLOSE + PAD)
        o = {'day': day, 'minute_of_session': (t - PAD) // 60}
        for side, sg in SIDES.items():
            for tp, sl in configs():
                k = dict(SLS)[sl]
                r = bracket(g, t, sg, H, tp / 1e4, None if k is None else k * tp / 1e4,
                            taker_bps=FEE_RT / 2, maker_bps=FEE_RT / 2)
                n = name(tp, sl, side)
                o[f'y_{n}'] = r['hit_tp'].astype(np.int8)
                o[f'g_{n}'] = r['gross'].astype(np.float32)
                o[f'x_{n}'] = ((t - PAD + 1 + r['i_exit'] + 1) / 60.0).astype(np.float32)  # exit, minutes
        parts.append(pd.DataFrame(o))
        print('outcomes', day, flush=True)
    out = pd.concat(parts, ignore_index=True)
    out.to_parquet(path, index=False)
    return out


def one_pos(day, minute, exit_min, sig):
    """Signals taken with one position per side; the position frees at its own exit."""
    take, free_at, cur = [], -1.0, None
    for i in np.flatnonzero(sig):
        if day[i] != cur:
            cur, free_at = day[i], -1.0
        if minute[i] + 1 >= free_at:            # decision at end of minute m = minute m + 1 from open
            take.append(i)
            free_at = exit_min[i]
    return np.array(take, dtype=int)


def be_hit(g, y, cost):
    """Hit rate needed to break even given mean loss on misses."""
    loss = g[y == 0].mean() if (y == 0).any() else 0.0
    win = g[y == 1].mean() if (y == 1).any() else 0.0
    return (cost - loss) / (win - loss) if win > loss else np.nan


def main():
    root = sys.argv[1]
    os.makedirs(OUT, exist_ok=True)
    df = pd.read_parquet(DATA)
    oc = build_outcomes(root, df)
    assert (oc.day.to_numpy() == df.day.to_numpy()).all() and \
           (oc.minute_of_session.to_numpy() == df.minute_of_session.to_numpy()).all()
    # sanity: TP16 / no stop must equal the dataset labels (>= vs > on a continuous move)
    for side, y in (('short', 'y_fall'), ('long', 'y_rise')):
        agree = (oc['y_' + name(16, 'none', side)] == df[y]).mean()
        print(f'check {side} tp16 none vs {y}: agreement {agree:.4f}')
    feats = [c for c in df.columns if c not in NON_FEAT]
    X = df[feats].to_numpy(np.float32)
    days = np.array(sorted(df.day.unique()))
    day, minute = df.day.to_numpy(), df.minute_of_session.to_numpy()

    # ------------------------------------------------------------------ 1. base rates, all data
    base = []
    for side in SIDES:
        for tp, sl in configs():
            n = name(tp, sl, side)
            y, g, x = oc[f'y_{n}'].to_numpy(), oc[f'g_{n}'].to_numpy(), oc[f'x_{n}'].to_numpy()
            first = np.where(y == 1, 'tp', np.where(np.isclose(x - minute - 1, 60, atol=1 / 60), 'time', 'stop'))
            pd_rate = pd.Series(y).groupby(day).mean()
            r = dict(side=side, tp=tp, sl=sl, rows=len(y), positives=int(y.sum()), base_rate=y.mean(),
                     day_rate_p10=pd_rate.quantile(.1), day_rate_p90=pd_rate.quantile(.9),
                     stop_share=(first == 'stop').mean(), time_share=(first == 'time').mean(),
                     mean_win=g[y == 1].mean(), mean_loss=g[y == 0].mean(),
                     mean_hold_min=(x - minute - 1).mean())
            for s in SLIPS:
                c = FEE_RT + 2 * s
                r[f'be_hit_slip{s:g}'] = be_hit(g, y, c)
                r[f'always_net_slip{s:g}'] = g.mean() - c
            base.append(r)
    base = pd.DataFrame(base)
    base.to_csv(f'{OUT}/base_rates.csv', index=False)

    # ------------------------------------------------------------------ 2. walk-forward predictions
    pred_path = f'{OUT}/predictions.parquet'
    if os.path.exists(pred_path):
        P = pd.read_parquet(pred_path)
    else:
        P = {}
        folds = [(days[:i], days[i:i + BLOCK]) for i in range(FIRST, len(days), BLOCK)]
        for k, (trd, ted) in enumerate(folds):
            tr, te = np.isin(day, trd), np.isin(day, ted)
            fi, va = np.isin(day, trd[:-BLOCK]), np.isin(day, trd[-BLOCK:])
            for side in SIDES:
                for tp, sl in configs():
                    n = name(tp, sl, side)
                    Y = oc[f'y_{n}'].to_numpy()
                    for m, mk in MODELS.items():
                        key = f'{n}_{m}'
                        if key not in P:
                            P[key] = np.full(len(df), np.nan)
                            for q in QS:
                                P[f'{key}_thr{q}'] = np.full(len(df), np.nan)
                        pv = mk().fit(X[fi], Y[fi]).predict_proba(X[va])[:, 1]
                        P[key][te] = mk().fit(X[tr], Y[tr]).predict_proba(X[te])[:, 1]
                        for q in QS:
                            P[f'{key}_thr{q}'][te] = np.quantile(pv, 1 - q)
            print(f'fold {k}: test {ted[0]}..{ted[-1]}', flush=True)
        P = pd.DataFrame(P)
        P.to_parquet(pred_path, index=False)

    # ------------------------------------------------------------------ 3. evaluation per period
    period = np.where(np.isin(day, days[FIRST:DEV_END]), 'dev', np.where(np.isin(day, days[DEV_END:]), 'hold', ''))
    rng = np.random.default_rng(0)
    rows = []
    for per in ('dev', 'hold'):
        msk = period == per
        dd_, mm_ = day[msk], minute[msk]
        n_days = len(np.unique(dd_))
        for side in SIDES:
            for tp, sl in configs():
                n = name(tp, sl, side)
                y = oc[f'y_{n}'].to_numpy()[msk]
                g = oc[f'g_{n}'].to_numpy()[msk]
                x = oc[f'x_{n}'].to_numpy()[msk]
                for m in MODELS:
                    p = P[f'{n}_{m}'].to_numpy()[msk]
                    auc = roc_auc_score(y, p) if 0 < y.mean() < 1 else np.nan
                    ap = average_precision_score(y, p) if y.any() else np.nan
                    for q in QS:
                        sig = p >= P[f'{n}_{m}_thr{q}'].to_numpy()[msk]
                        take = one_pos(dd_, mm_, x, sig)
                        rnd = np.mean([g[rng.random(len(g)) < sig.mean()].mean() for _ in range(100)])
                        for s in SLIPS:
                            c = FEE_RT + 2 * s
                            dpn = pd.Series(g[take] - c, index=dd_[take]).groupby(level=0).sum() \
                                .reindex(np.unique(dd_), fill_value=0)
                            rows.append(dict(
                                period=per, side=side, tp=tp, sl=sl, model=m, top=q, slip=s,
                                base_rate=y.mean(), auc=auc, prauc=ap, signal_rate=sig.mean(),
                                precision=y[sig].mean() if sig.any() else np.nan,
                                recall=(y.astype(bool) & sig).sum() / max(y.sum(), 1),
                                be_hit=be_hit(g, y, c),
                                net_signal=g[sig].mean() - c if sig.any() else np.nan,
                                rand_net_signal=rnd - c,
                                trades=len(take), trades_day=len(take) / n_days,
                                hit_trade=y[take].mean() if len(take) else np.nan,
                                net_trade=(g[take] - c).mean() if len(take) else np.nan,
                                total_bps=dpn.sum(),
                                day_t=dpn.mean() / dpn.std() * np.sqrt(len(dpn)) if dpn.std() > 0 else np.nan,
                                pos_days=(dpn > 0).mean()))
    ev = pd.DataFrame(rows)
    ev.to_csv(f'{OUT}/eval.csv', index=False)

    dev = ev[(ev.period == 'dev') & (ev.slip == SEL_SLIP) & (ev.trades >= MIN_TRADES)]
    best = dev.sort_values('net_trade', ascending=False).groupby('side').head(1)
    key = ['side', 'tp', 'sl', 'model', 'top']
    sel = ev.merge(best[key], on=key)
    sel.to_csv(f'{OUT}/selected.csv', index=False)
    print(f'\nselected on DEV (slip {SEL_SLIP}, >= {MIN_TRADES} trades):')
    print(best[key + ['net_trade', 'trades', 'day_t']].to_string(index=False))
    print(f'written to {OUT}/')


if __name__ == '__main__':
    main()
