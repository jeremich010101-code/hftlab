"""Strategy-free label test: does the feature set predict forward mid return (direction + size), leak-free?

Label (no target / stop / side): for decision row t,
    t_e   = first raw snapshot strictly after t and at/after t + LAT_MS   (the book you actually trade against;
            removes the stale-book leak of the 5 s thinned data, see memory stale-book-leak)
    ret_H = log(mid(t_e + H) / mid(t_e)) * 1e4        mid(t_e + H) = last snapshot at or before t_e + H
    z_H   = clip(ret_H / sigma_H, -5, 5)              sigma_H = rv_bps_w600(t) * sqrt(H / 3600) (causal)
Rows: hftlab dataset rows valid for H = 1200 (same rows for every H); exit snapshot must be <= STALE_MS old.

Model: LightGBM regression on z_H (vol-scaled, so predicting volatility earns nothing), trained on a 15 s sub-grid of
the train split, early stopping on dev. Chronological 60/20/20 split, purged by H + latency + 60 s.

Evaluation (holdout; dev in parentheses where useful):
  IC       Spearman(pred, ret_H) pooled and per day (mean, t-stat over days)
  dir AUC  AUC of pred for sign(ret_H) on rows where the mid moved
  leak     IC of the same predictions against the stale as-of label ret from mid(t) to mid(t + H)
  singles  IC of a few raw features (momentum, last-trade gap) vs fresh and stale labels
  trades   decision layer: |pred| above the dev top-q quantile, side = sign(pred), time exit at t_e + H, one position
           at a time. gross_mid = signed mid return; taker = cross the spread at both ends minus 2 x fee.
Usage: .venv/Scripts/python -m experiments.fwd_return_test [SOL|SP500 ...]
"""
from __future__ import annotations

import gc
import json
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from hftlab import config as C
from hftlab import dataset as D
from hftlab import market as M
from hftlab.splits import assign, boundaries

RUNS = {"SOL": "exp_20261109_131648_32e788", "SP500": "exp_20261109_103822_826d50"}
HORIZONS = (30, 60, 300, 1200)
LAT_MS = 500
STALE_MS = 30_000
TRAIN_STEP_MS = 15_000
QS = (0.1, 0.02, 0.005)
SINGLES = ("ret_bps_w60", "ret_bps_w300", "tr_last_gap_bps")
OUT = C.ROOT / "results" / "fwd_return_test"
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()
PRM = {"objective": "regression", "metric": "l2", "learning_rate": .05, "num_leaves": 31, "feature_fraction": .5,
       "bagging_fraction": .7, "bagging_freq": 1, "lambda_l2": 10, "min_data_in_leaf": 1000, "seed": 42,
       "deterministic": True, "num_threads": 0, "verbose": -1}


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def raw_book(man):
    cfg = C.DatasetConfig(**man["config"])
    avail = set(M.raw_days(inst=cfg.instrument))
    b = pl.concat([D._top_of_book(cfg, d) for d in man["days"] if d in avail])
    b = b.unique("t", keep="last", maintain_order=True).sort("t")
    return b["t"].to_numpy().astype(np.int64), b["bid"].to_numpy(), b["ask"].to_numpy()


def asof(bt, ts):
    j = np.searchsorted(bt, ts, side="right") - 1
    return j, np.clip(j, 0, len(bt) - 1)


def seq_take(t_ent, t_exit, sig):
    """Indices of non-overlapping trades (one position at a time) in time order."""
    busy, out = -1, []
    for i in np.flatnonzero(sig):
        if t_ent[i] >= busy:
            out.append(i)
            busy = t_exit[i]
    return np.array(out, int)


def daily_ic(day, a, b):
    ics = []
    for d in np.unique(day):
        m = day == d
        if m.sum() > 200:
            ics.append(spearmanr(a[m], b[m]).statistic)
    ics = np.array(ics)
    return float(ics.mean()), float(ics.mean() / ics.std(ddof=1) * np.sqrt(len(ics))), float((ics > 0).mean()), len(ics)


def run(inst):
    cfg = C.ExperimentConfig(**json.loads((C.RUNS_DIR / RUNS[inst] / "config.json").read_text()))
    fee = float(cfg.backtest.fees.taker_bps if cfg.backtest.fees.taker_bps is not None else C.INSTRUMENTS[cfg.dataset.instrument]["fee_bps"])
    man = D.prepare(cfg.dataset, log=lambda *_: None)
    data = D.load_dataset(man, 20, 1200, 1200, side="both", kind="touch")
    cols = list(data["feature_names"])
    X = data["X"].to_numpy(np.float32)
    t, bid0, ask0 = data["t"], data["bid"], data["ask"]
    del data
    gc.collect()
    mid0 = (bid0 + ask0) / 2
    log(f"[{inst}] loaded {X.shape}, fee {fee} bps/side, period {man['days'][0]}..{man['days'][-1]}")

    bt, bb, ba = raw_book(man)
    bm = (bb + ba) / 2
    log(f"[{inst}] raw book {len(bt):,} snapshots; median gap {np.median(np.diff(bt)) / 1000:.2f} s")
    k = np.maximum(np.searchsorted(bt, t + LAT_MS, side="left"), np.searchsorted(bt, t, side="right"))
    kc = np.clip(k, 0, len(bt) - 1)
    ent_ok = (k < len(bt)) & (bt[kc] - (t + LAT_MS) <= STALE_MS)
    te, mid_e, bid_e, ask_e = bt[kc], bm[kc], bb[kc], ba[kc]
    log(f"[{inst}] entry snapshot delay after t: median {np.median(te - t) / 1000:.2f} s, 90% {np.quantile(te - t, .9) / 1000:.2f} s; "
        f"book at t median age {np.median(t - bt[asof(bt, t)[1]]) / 1000:.2f} s")

    sp = cfg.split.model_copy(update={"mode": "chronological", "train_frac": .6, "val_frac": .2})
    parts = boundaries(man["period"]["start_ms"], man["period"]["end_ms"], sp)
    part, _ = assign(t, parts, max(HORIZONS) * 1000 + LAT_MS + STALE_MS, 60_000)
    tr_all, dv, ho = (np.flatnonzero(part == n) for n in ("train", "val", "test"))
    tr = tr_all[t[tr_all] % TRAIN_STEP_MS == 0]
    log(f"[{inst}] split train {len(tr):,} (of {len(tr_all):,}) dev {len(dv):,} holdout {len(ho):,}")
    day = t // 86_400_000
    rv = X[:, cols.index("rv_bps_w600")].astype(float)
    rv = np.where(np.isfinite(rv) & (rv > 0), rv, np.nanmedian(rv[tr]))

    rows, trades, singles = [], [], []
    for H in HORIZONS:
        jx, jxc = asof(bt, te + H * 1000)
        ok = ent_ok & (jx > k) & ((te + H * 1000) - bt[jxc] <= STALE_MS)
        ret = np.where(ok, np.log(bm[jxc] / mid_e) * 1e4, np.nan)
        js, jsc = asof(bt, t + H * 1000)
        ret_stale = np.log(bm[jsc] / mid0) * 1e4                       # old-style label: as-of mid(t) -> mid(t + H)
        tk_long = (bb[jxc] - ask_e) / mid_e * 1e4                       # buy ask at entry, sell bid at exit
        tk_short = (bid_e - ba[jxc]) / mid_e * 1e4
        z = np.clip(ret / (rv * np.sqrt(H / 3600)), -5, 5)
        a_tr, a_dv, a_ho = (ix[ok[ix]] for ix in (tr, dv, ho))
        log(f"[{inst}] H={H}s valid {ok.mean():.3f}; holdout median |ret| {np.median(np.abs(ret[a_ho])):.2f} bps, "
            f"median spread {np.median((ask_e - bid_e)[a_ho] / mid_e[a_ho] * 1e4):.2f} bps, "
            f"corr(fresh, stale label) {np.corrcoef(ret[a_ho], ret_stale[a_ho])[0, 1]:.3f}")
        for c in SINGLES:
            if c in cols:
                v = X[a_ho, cols.index(c)].astype(float)
                f = np.isfinite(v)
                singles.append({"inst": inst, "H": H, "feature": c, "ic_fresh": spearmanr(v[f], ret[a_ho][f]).statistic,
                                "ic_stale": spearmanr(v[f], ret_stale[a_ho][f]).statistic})
        m = lgb.train(PRM, lgb.Dataset(X[a_tr], z[a_tr]), 2000, valid_sets=[lgb.Dataset(X[a_dv], z[a_dv])],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        p_dv, p_ho = m.predict(X[a_dv], num_iteration=m.best_iteration), m.predict(X[a_ho], num_iteration=m.best_iteration)
        mv_dv, mv_ho = ret[a_dv] != 0, ret[a_ho] != 0
        di = daily_ic(day[a_ho], p_ho, ret[a_ho])
        imp = pd.Series(m.feature_importance("gain"), index=cols).sort_values(ascending=False)
        r = {"inst": inst, "H": H, "best_iter": m.best_iteration,
             "dev_ic": spearmanr(p_dv, ret[a_dv]).statistic, "ho_ic": spearmanr(p_ho, ret[a_ho]).statistic,
             "ho_ic_day_mean": di[0], "ho_ic_day_t": di[1], "ho_ic_day_pos": di[2], "ho_days": di[3],
             "ho_ic_vs_stale": spearmanr(p_ho, ret_stale[a_ho]).statistic,
             "dev_dir_auc": roc_auc_score(ret[a_dv][mv_dv] > 0, p_dv[mv_dv]), "ho_dir_auc": roc_auc_score(ret[a_ho][mv_ho] > 0, p_ho[mv_ho]),
             "ho_median_abs_ret": float(np.median(np.abs(ret[a_ho]))), "top_features": ", ".join(imp.index[:5])}
        rows.append(r)
        log(f"[{inst}] H={H}s iter {r['best_iter']} | IC dev {r['dev_ic']:+.4f} ho {r['ho_ic']:+.4f} (daily {di[0]:+.4f}, t={di[1]:.1f}, "
            f"{di[2]:.0%} days >0) | vs stale label {r['ho_ic_vs_stale']:+.4f} | dir AUC dev {r['dev_dir_auc']:.4f} ho {r['ho_dir_auc']:.4f} "
            f"| top {r['top_features']}")
        conf_dv = np.abs(p_dv)
        for q in QS:
            thr = np.quantile(conf_dv, 1 - q)
            for seg, ix, p in (("dev", a_dv, p_dv), ("ho", a_ho, p_ho)):
                s = np.abs(p) >= thr
                tk = seq_take(te[ix], te[ix] + H * 1000, s)
                side = np.sign(p[tk])
                g = side * ret[ix][tk]
                tkr = np.where(side > 0, tk_long[ix][tk], tk_short[ix][tk])
                trades.append({"inst": inst, "H": H, "top_q": q, "seg": seg, "n_signals": int(s.sum()), "n_trades": len(tk),
                               "hit": float((g > 0).mean()) if len(tk) else np.nan,
                               "gross_mid_bps": float(g.mean()) if len(tk) else np.nan,
                               "gross_mid_se": float(g.std(ddof=1) / np.sqrt(len(tk))) if len(tk) > 1 else np.nan,
                               "taker_spread_bps": float(tkr.mean()) if len(tk) else np.nan,
                               "taker_net_bps": float(tkr.mean() - 2 * fee) if len(tk) else np.nan})
            tr_ = trades[-1]
            log(f"    top {q:.1%}: holdout {tr_['n_trades']} trades, hit {tr_['hit']:.3f}, gross mid {tr_['gross_mid_bps']:+.2f} "
                f"± {tr_['gross_mid_se']:.2f}, after spread {tr_['taker_spread_bps']:+.2f}, net {tr_['taker_net_bps']:+.2f} bps "
                f"(dev gross {trades[-2]['gross_mid_bps']:+.2f})")
        pd.DataFrame(rows).to_csv(OUT / f"model_{inst}.csv", index=False)
        pd.DataFrame(trades).to_csv(OUT / f"trades_{inst}.csv", index=False)
        pd.DataFrame(singles).to_csv(OUT / f"singles_{inst}.csv", index=False)
    for s in singles:
        log(f"[{inst}] single H={s['H']} {s['feature']}: IC fresh {s['ic_fresh']:+.4f} stale {s['ic_stale']:+.4f}")


if __name__ == "__main__":
    for inst in (sys.argv[1:] or ["SOL", "SP500"]):
        run(inst)
        gc.collect()
    log(f"done -> {OUT}")
