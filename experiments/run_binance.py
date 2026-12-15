"""Multi-day test on free Binance data (SPYUSDT / QQQUSDT, 145 US trading days each).

Split by DAY (no row of a test day is ever used for fitting or tuning):
  dev   : first 60% of days  -> walk-forward by day: train on all previous dev days, test next day
  hold  : last 40% of days   -> train once on all dev days (config frozen from dev), test each day
Within a day, rows whose label horizon runs past 20:00 UTC are NaN (no cross-day leakage).

Labels (theta in {0.1%, 0.2%}, H in {300, 600, 900, 1200, 1800} s):
  drop : user's label, 1 if ask <= bid_t*(1-theta) within H  -> short
  rise : mirror label, 1 if bid >= ask_t*(1+theta) within H  -> long
Model: LightGBM (balanced, regularised). Signal: p >= threshold, threshold = top-q quantile of
the model's predictions on the TRAINING days (q in {0.95, 0.99}). Decision every 10 s.
Trading: one position at a time per day, 1 s latency, market entry, exit at take-profit (maker
limit) or at H (market). Fees: taker 4 bps, maker 0 bps (Binance TradFi, Regular tier); plus a
1-tick slippage variant. Benchmarks: always-short / always-long at the same decision times, and
the model signal shuffled across decision times within each day.
"""
import argparse
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hft.backtest import simulate_bps
from hft.binance import build_day, features, trading_days
from hft.labels import drop_label, first_touch

ROOT = 'D:/Ron-Workspace/Research/Trading/downloads'
STEP, LATENCY = 10, 1
COSTS = {'fee': dict(taker_bps=4.0, maker_bps=0.0, slip_ticks=0.0),
         'fee+slip': dict(taker_bps=4.0, maker_bps=0.0, slip_ticks=1.0)}


def rise_label(g, H, theta):
    t_up, _ = first_touch(g, H, theta)
    y = (t_up <= H).astype(float)
    y[len(g) - H:] = np.nan
    return y


def load(symbol, cache):
    path = os.path.join(cache, f'{symbol}_days.pkl')
    if os.path.exists(path):
        return pickle.load(open(path, 'rb'))
    days = {}
    for d in trading_days(ROOT, symbol):
        g = build_day(ROOT, symbol, d)
        if (g.n_ticks > 0).mean() < 0.05:          # skip near-empty days (e.g. early listing)
            continue
        days[d] = (g, features(g).astype(np.float32))
    pickle.dump(days, open(path, 'wb'))
    return days


def make_model():
    import lightgbm as lgb
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=500,
                              subsample=0.5, subsample_freq=1, colsample_bytree=0.7, reg_lambda=10.0,
                              class_weight='balanced', verbose=-1, n_jobs=8)


def stack(days, names, H, theta, side):
    X, y = [], []
    for d in names:
        g, f = days[d]
        lab = drop_label(g, H, theta) if side < 0 else rise_label(g, H, theta)
        rows = np.arange(0, len(g), STEP)
        ok = rows[~np.isnan(lab[rows])]
        X.append(f.values[ok]); y.append(lab[ok])
    return np.vstack(X), np.concatenate(y)


def trade_day(g, sig_rows, side, H, theta, cost):
    tr = simulate_bps(g, sig_rows, side, H, theta, 'tp', latency=LATENCY, one_position=True, **cost)
    return tr['net']


def evaluate(days, test_names, model, thr, H, theta, side, rng):
    out = []
    for d in test_names:
        g, f = days[d]
        rows = np.arange(0, len(g) - H - LATENCY - 1, STEP)
        p = model.predict_proba(f.values[rows])[:, 1]
        lab = drop_label(g, H, theta) if side < 0 else rise_label(g, H, theta)
        rec = {'day': d, 'pos_rate': float(np.nanmean(lab[rows]))}
        for q, t in thr.items():
            sig = rows[p >= t]
            rec[f'n_sig_q{q}'] = len(sig)
            rec[f'prec_q{q}'] = float(np.nanmean(lab[sig])) if len(sig) else np.nan
            for cn, c in COSTS.items():
                net = trade_day(g, sig, side, H, theta, c)
                rec[f'net_q{q}_{cn}'] = float(net.sum()); rec[f'tr_q{q}_{cn}'] = len(net)
                if cn == 'fee':
                    k = len(sig)
                    sh = [trade_day(g, np.sort(rng.choice(rows, k, replace=False)), side, H, theta, c).sum()
                          if k else 0.0 for _ in range(20)]
                    rec[f'shuf_q{q}'] = float(np.mean(sh))
        for cn, c in COSTS.items():
            rec[f'always_{cn}'] = float(trade_day(g, rows, side, H, theta, c).sum())
        try:
            from sklearn.metrics import roc_auc_score
            m = ~np.isnan(lab[rows])
            rec['auc'] = roc_auc_score(lab[rows][m], p[m]) if len(np.unique(lab[rows][m])) == 2 else np.nan
        except ValueError:
            rec['auc'] = np.nan
        out.append(rec)
    return out


def run(symbol, days, H, theta, side, cache, n_min_train=20):
    tag = f'{symbol}_{"short" if side < 0 else "long"}_th{theta}_H{H}'
    path = os.path.join(cache, tag + '.pkl')
    if os.path.exists(path):
        return pickle.load(open(path, 'rb'))
    names = sorted(days)
    n_dev = int(len(names) * 0.6)
    dev, hold = names[:n_dev], names[n_dev:]
    rng = np.random.default_rng(0)
    res = []
    # dev: expanding walk-forward by day, refit every 10 days
    for i in range(n_min_train, n_dev, 10):
        X, y = stack(days, dev[:i], H, theta, side)
        if y.sum() < 50:
            continue
        m = make_model().fit(X, y)
        ptr = m.predict_proba(X)[:, 1]
        thr = {q: float(np.quantile(ptr, q)) for q in (0.95, 0.99)}
        for r in evaluate(days, dev[i:i + 10], m, thr, H, theta, side, rng):
            res.append({**r, 'split': 'dev'})
    # holdout: one model trained on all dev days
    X, y = stack(days, dev, H, theta, side)
    if y.sum() >= 50:
        m = make_model().fit(X, y)
        ptr = m.predict_proba(X)[:, 1]
        thr = {q: float(np.quantile(ptr, q)) for q in (0.95, 0.99)}
        for r in evaluate(days, hold, m, thr, H, theta, side, rng):
            res.append({**r, 'split': 'hold'})
    out = pd.DataFrame(res).assign(symbol=symbol, side='short' if side < 0 else 'long', theta=theta, H=H)
    pickle.dump(out, open(path, 'wb'))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--symbols', default='SPYUSDT,QQQUSDT')
    ap.add_argument('--thetas', default='0.001,0.002')
    ap.add_argument('--horizons', default='300,600,900,1200,1800')
    ap.add_argument('--out', default='results/binance')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    allres = []
    for s in a.symbols.split(','):
        t0 = time.time()
        days = load(s, a.out)
        print(f'{s}: {len(days)} days loaded ({time.time() - t0:.0f}s)', flush=True)
        for th in map(float, a.thetas.split(',')):
            for H in map(int, a.horizons.split(',')):
                for side in (-1, 1):
                    t0 = time.time()
                    r = run(s, days, H, th, side, a.out)
                    allres.append(r)
                    for sp in ('dev', 'hold'):
                        x = r[r.split == sp]
                        if len(x):
                            print(f"  {s} {'short' if side < 0 else 'long '} th={th} H={H:4d} {sp:4s} days={len(x):3d} "
                                  f"auc={x.auc.mean():.3f} q99 prec={x['prec_q0.99'].mean():.3f} net={x['net_q0.99_fee'].sum():8.1f}bps "
                                  f"(+slip {x['net_q0.99_fee+slip'].sum():8.1f}) shuffled={x['shuf_q0.99'].sum():8.1f} "
                                  f"always={x['always_fee'].sum():9.1f} [{time.time() - t0:.0f}s]", flush=True)
                    pd.concat(allres).to_csv(os.path.join(a.out, 'per_day.csv'), index=False)


if __name__ == '__main__':
    main()
