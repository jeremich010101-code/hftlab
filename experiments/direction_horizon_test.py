"""Direction skill vs horizon on SOL, and whether BTC adds lead information.

Dataset and chronological split are the same as exp_20261109_131648_32e788 (SOL 5 s grid, 277 features, train / dev / holdout).
Leak-free reference (2026-11-09 fix, see hftlab backtest.entry_book = next): the SOL book is thinned to ~5 s, so the
as-of mid at t can be seconds older than the trade features. Returns therefore start at t0 = the first raw SOL snapshot
strictly after t (what a taker order sent at t could fill against at the earliest), and end at the last snapshot
<= t0 + H (age <= 10 s). For each horizon H:
  y = 1 if SOL mid(t0+H) > mid(t0), on rows where the mid moved (zero-move rows dropped)
  base  = LightGBM on the existing SOL features
  +btc  = base + causal BTC trade features at t (trade-price log-returns and signed notional flow over past windows;
          only BTC trades with t_rx <= t on the same receive clock)
Reports dev / holdout AUC, holdout accuracy in the top-confidence decile / 1%, and the average signed mid return captured
by the top-confidence signals (gross, time exit at H, no latency, overlapping signals). Compare it with 9 bps taker fees + spread.
Also reports raw information coefficients (Spearman) of the BTC features with SOL forward returns.
Usage: uv run python -m experiments.direction_horizon_test
"""
from __future__ import annotations

import json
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

EID = "exp_20261109_131648_32e788"
HORIZONS = (10, 30, 60, 120, 300, 600, 1200)
BTC_W = (5, 10, 30, 60, 120, 300)
TRAIN_STEP_MS = 15_000            # train on a 15 s sub-grid (speed); evaluate on every 5 s row
OUT = C.ROOT / "results" / "direction_horizon_leakfree"
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()
PRM = {"objective": "binary", "metric": "auc", "learning_rate": .05, "num_leaves": 31, "feature_fraction": .5,
       "bagging_fraction": .7, "bagging_freq": 1, "lambda_l2": 10, "min_data_in_leaf": 1000, "seed": 42,
       "deterministic": True, "num_threads": 0, "verbose": -1}


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def raw_book(man):
    """All valid raw SOL top-of-book snapshots (t, mid) on the dataset clock."""
    cfg = C.DatasetConfig(**man["config"])
    avail = set(M.raw_days(inst=cfg.instrument))
    b = pl.concat([D._top_of_book(cfg, d) for d in man["days"] if d in avail]).unique("t", keep="last").sort("t")
    return b["t"].to_numpy(), ((b["bid"] + b["ask"]) / 2).to_numpy(), ((b["ask"] - b["bid"]) / ((b["bid"] + b["ask"]) / 2) * 1e4).to_numpy()


def btc_features(days, t):
    """Causal BTC trade features at grid times t (ms, receive clock)."""
    fr = []
    for d in days:
        try:
            fr.append(M.load_day(d, "trades", inst="BTC").select("t_rx", "price", "qty", "sign"))
        except Exception as e:      # noqa: BLE001  (missing day -> features NaN there)
            log(f"  BTC trades {d}: {e}")
    tr = pl.concat(fr).sort("t_rx", maintain_order=True)
    tt, px = tr["t_rx"].to_numpy(), tr["price"].to_numpy()
    cf = np.concatenate([[0.0], np.cumsum((tr["sign"] * tr["qty"] * tr["price"]).to_numpy())])
    log(f"  BTC trades: {len(tt):,}")

    def at(ts):
        return np.searchsorted(tt, ts, side="right") - 1      # last trade with t_rx <= ts

    i0 = at(t)
    ok0 = i0 >= 0
    p0 = np.where(ok0, px[np.clip(i0, 0, None)], np.nan)
    out = {"btc_since_trade_s": np.where(ok0, (t - tt[np.clip(i0, 0, None)]) / 1000, np.nan)}
    for w in BTC_W:
        iw = at(t - w * 1000)
        okw = ok0 & (iw >= 0) & (t - tt[np.clip(iw, 0, None)] < (w + 30) * 1000)   # stale lookback -> NaN
        pw = np.where(okw, px[np.clip(iw, 0, None)], np.nan)
        out[f"btc_ret_bps_{w}"] = np.log(p0 / pw) * 1e4
        out[f"btc_flow_usd_{w}"] = np.where(okw, cf[i0 + 1] - cf[np.clip(iw, -1, None) + 1], np.nan)
    return pd.DataFrame(out)


def fit(X, y, Xv, yv):
    m = lgb.train(PRM, lgb.Dataset(X, y), 1000, valid_sets=[lgb.Dataset(Xv, yv)],
                  callbacks=[lgb.early_stopping(50, verbose=False)])
    return m


def main():
    cfg = C.ExperimentConfig(**json.loads((C.RUNS_DIR / EID / "config.json").read_text()))
    man = D.prepare(cfg.dataset, log=lambda *_: None)
    data = D.load_dataset(man, 20, 1200, 1200, side="both", kind="touch")
    X = data["X"].to_numpy(np.float32)
    cols = list(data["feature_names"])
    t, mid0 = data["t"], (data["bid"] + data["ask"]) / 2
    spread_bps = (data["ask"] - data["bid"]) / mid0 * 1e4
    del data
    log(f"loaded {X.shape}; median spread {np.median(spread_bps):.2f} bps")

    parts = boundaries(man["period"]["start_ms"], man["period"]["end_ms"], cfg.split)
    part, _ = assign(t, parts, 1200_000, 60_000)
    tr_all, dv, ho = (np.flatnonzero(part == n) for n in ("train", "val", "test"))
    tr = tr_all[t[tr_all] % TRAIN_STEP_MS == 0]
    log(f"split train {len(tr):,} (of {len(tr_all):,}, 15 s grid) dev {len(dv):,} holdout {len(ho):,}")

    bt, bmid, bspr = raw_book(man)
    k0 = np.searchsorted(bt, t, side="right")                 # first snapshot strictly after the decision
    k0c = np.clip(k0, 0, len(bt) - 1)
    ok0 = (k0 < len(bt)) & (bt[k0c] - t <= 10_000)
    t0, mid_ref, spread_ref = bt[k0c], bmid[k0c], bspr[k0c]
    log(f"raw SOL snapshots {len(bt):,}; decision -> first later snapshot delay median {np.median((t0 - t)[ok0]) / 1000:.2f} s; "
        f"spread there median {np.median(spread_ref[ok0]):.2f} bps")
    B = btc_features(man["days"], t)
    bcols = list(B.columns)
    XB = np.hstack([X, B.to_numpy(np.float32)])
    log(f"BTC features: {bcols}; NaN share {np.isnan(B.to_numpy()).mean():.4f}")

    rows, ics = [], []
    for H in HORIZONS:
        j = np.searchsorted(bt, t0 + H * 1000, side="right") - 1    # last snapshot <= t0 + H
        jc = np.clip(j, 0, len(bt) - 1)
        okf = ok0 & (j > k0) & (t0 + H * 1000 - bt[jc] <= 10_000)
        ret = np.where(okf, np.log(bmid[jc] / mid_ref) * 1e4, np.nan)
        mv = np.isfinite(ret) & (ret != 0)
        y = (ret > 0).astype(np.int8)
        a_tr, a_dv, a_ho = tr[mv[tr]], dv[mv[dv]], ho[mv[ho]]
        log(f"H={H}s: moved rows train {mv[tr].mean():.3f} holdout {mv[ho].mean():.3f}; median |ret| holdout "
            f"{np.nanmedian(np.abs(ret[a_ho])):.2f} bps; up share holdout {y[a_ho].mean():.3f}")
        # leak check: the stale-snapshot feature should have ~no IC against the leak-free return
        for c in ("tr_last_gap_bps", "tr_ret_bps_w10"):
            v = X[a_ho, cols.index(c)]
            ok = np.isfinite(v)
            log(f"  leak check IC({c}, ret) holdout {spearmanr(v[ok], ret[a_ho][ok]).statistic:+.4f}")
        for c in bcols:      # raw IC on holdout moved rows
            v = B[c].to_numpy()[a_ho]
            ok = np.isfinite(v)
            ics.append({"H": H, "feature": c, "ic_holdout": spearmanr(v[ok], ret[a_ho][ok]).statistic,
                        "ic_dev": spearmanr(B[c].to_numpy()[a_dv][np.isfinite(B[c].to_numpy()[a_dv])],
                                            ret[a_dv][np.isfinite(B[c].to_numpy()[a_dv])]).statistic})
        for tag, XX in (("base", X), ("base+btc", XB)):
            m = fit(XX[a_tr], y[a_tr], XX[a_dv], y[a_dv])
            p_dv = m.predict(XX[a_dv], num_iteration=m.best_iteration)
            p_ho = m.predict(XX[a_ho], num_iteration=m.best_iteration)
            r = {"H": H, "model": tag, "best_iter": m.best_iteration, "dev_auc": roc_auc_score(y[a_dv], p_dv),
                 "ho_auc": roc_auc_score(y[a_ho], p_ho), "ho_acc": ((p_ho > .5) == y[a_ho]).mean(),
                 "ho_median_abs_ret_bps": float(np.median(np.abs(ret[a_ho]))),
                 "median_spread_bps": float(np.median(spread_ref[a_ho]))}
            conf_dv, conf_ho = np.abs(p_dv - .5), np.abs(p_ho - .5)
            sgn = np.where(p_ho > .5, 1, -1)
            for q in (.1, .01):
                thr = np.quantile(conf_dv, 1 - q)
                s = conf_ho >= thr
                r[f"ho_top{q:g}_n"] = int(s.sum())
                r[f"ho_top{q:g}_acc"] = float(((p_ho[s] > .5) == y[a_ho][s]).mean()) if s.any() else np.nan
                r[f"ho_top{q:g}_gross_bps"] = float((sgn[s] * ret[a_ho][s]).mean()) if s.any() else np.nan
            if tag == "base+btc":
                imp = pd.Series(m.feature_importance("gain"), index=cols + bcols)
                r["btc_gain_share"] = float(imp[bcols].sum() / imp.sum())
                r["top_btc_feature"] = imp[bcols].idxmax()
            rows.append(r)
            log(f"  {tag:9s} iter {r['best_iter']:4d} AUC dev {r['dev_auc']:.4f} ho {r['ho_auc']:.4f} | top10% acc "
                f"{r['ho_top0.1_acc']:.3f} gross {r['ho_top0.1_gross_bps']:+.2f} bps | top1% acc {r['ho_top0.01_acc']:.3f} "
                f"gross {r['ho_top0.01_gross_bps']:+.2f} bps" + (f" | BTC gain share {r['btc_gain_share']:.3f} ({r['top_btc_feature']})"
                                                               if tag == "base+btc" else ""))
            pd.DataFrame(rows).to_csv(OUT / "results.csv", index=False)
            pd.DataFrame(ics).to_csv(OUT / "btc_ic.csv", index=False)
    log(f"done -> {OUT}")


if __name__ == "__main__":
    main()
