"""Direction skill in the US open window (09:30-11:10 New York, NYSE trading days) with order-flow, trade, open-interest
and funding features, trained ONLY on open-window rows.

Data: the prepared datasets of experiments/prep_tri.py (built from the raw Hyperliquid book/trades/mark/OI files;
groups depth, returns, quote_ofi, deep_book, trades, mark, oi, time, orderflow; 30 s grid; look-back 1200 s).
Label: leak-free forward mid log-return from the first raw snapshot >= t + 500 ms to + H (same as
experiments/more_data_test.py), vol-scaled target for training; taker fills at the touch for P&L.
Feature arms (same rows, same model):
  base   book / depth / returns / quote OFI / deep book / trades / OI / time  (the feature set of earlier tests)
  all    base + funding/basis (mark) + order flow (footprint, volume profile, CVD)
  flow   trades + order flow + OI + funding/basis + time only (no order-book features)
mark_age_s / oi_age_s are dropped (feed update interval changed 1 s -> 15 s in mid-2026: regime flag, not signal).
Walk-forward: expanding train, dev = last 28 days of available data (early stopping + |pred| thresholds),
test = one calendar month, pad = H + latency + stale + 60 s. Crypto: one pooled BTC+ETH+SOL model; SP500: own model.

Usage:  PYTHONPATH=. .venv/Scripts/python -m experiments.open_window_flow_test [crypto|sp500 ...]
Output: results/open_window_flow/blocks_<mkt>.csv, preds_<mkt>.parquet, summary_<mkts>.csv
"""
from __future__ import annotations

import gc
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
from experiments.fwd_return_test import LAT_MS, STALE_MS, daily_ic
from experiments.open_window_test import MARKETS, DEV_DAYS, ny_windows, target, trades
from experiments.prep_tri import cfg as tri_cfg

OUT = C.ROOT / "results" / "open_window_flow"
OUT.mkdir(parents=True, exist_ok=True)
HORIZONS = (300, 600, 900, 1200)
QS = (0.1, 0.02)
PRM = {"objective": "regression", "metric": "l2", "learning_rate": 0.03, "num_leaves": 15, "feature_fraction": 0.5,
       "bagging_fraction": 0.7, "bagging_freq": 1, "lambda_l2": 10, "min_data_in_leaf": 500, "seed": 42,
       "deterministic": True, "num_threads": 0, "verbose": -1}
DROP = ("mark_age_s", "oi_age_s", "us_session")
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def group_of(c):
    if c.startswith("of_"):
        return "orderflow"
    if c.startswith(("funding_", "basis_", "mark_", "index_ret", "mid_vs_index")):
        return "mark"
    if c.startswith("oi_"):
        return "oi"
    if c.startswith("tr_"):
        return "trades"
    if c.startswith(("hour_", "weekday")):
        return "time"
    return "book"


ARMS = {"base": {"book", "trades", "oi", "time"},
        "all": {"book", "trades", "oi", "time", "mark", "orderflow"},
        "flow": {"trades", "oi", "time", "mark", "orderflow"}}


def load(name):
    """Open-window rows of one prep_tri dataset (30 s grid), leak-free returns and taker fills for HORIZONS."""
    c = tri_cfg(name)
    man = D.prepare(c, log=lambda *_: None)
    fdir = C.PREP_DIR / "features" / man["keys"]["features"]
    ldir = C.PREP_DIR / "labels" / man["keys"]["labels"]
    cols = [k for k, w in man["feature_windows"].items() if w <= 1200 and k not in DROP]
    s_ms, e_ms = man["period"]["start_ms"], man["period"]["end_ms"]
    ts, xs = [], []
    for d in man["days"]:
        fe = pl.read_parquet(fdir / f"{d}.parquet", columns=["t", "since_gap_s", "valid_now"] + cols)
        lb = pl.read_parquet(ldir / f"{d}.parquet", columns=["t", "fwd_valid_1200"])
        assert fe.height == lb.height
        tt = fe["t"].to_numpy()
        keep = ((tt >= s_ms) & (tt < e_ms) & lb["fwd_valid_1200"].to_numpy() & (tt + 1_200_000 <= e_ms)
                & (fe["since_gap_s"].to_numpy() >= 1200) & fe["valid_now"].to_numpy() & ny_windows(tt)[0])
        f = fe.filter(pl.Series(keep))
        ts.append(f["t"].to_numpy())
        xs.append(f.select(cols).to_numpy().astype(np.float32))
    t, X = np.concatenate(ts), np.vstack(xs)
    avail = set(M.raw_days(inst=c.instrument))
    b = pl.concat([D._top_of_book(c, d) for d in man["days"] if d in avail]).unique("t", keep="last", maintain_order=True).sort("t")
    bt, bb, ba = b["t"].to_numpy().astype(np.int64), b["bid"].to_numpy(), b["ask"].to_numpy()
    bm = (bb + ba) / 2
    k = np.maximum(np.searchsorted(bt, t + LAT_MS, side="left"), np.searchsorted(bt, t, side="right"))
    kc = np.clip(k, 0, len(bt) - 1)
    ent_ok = (k < len(bt)) & (bt[kc] - (t + LAT_MS) <= STALE_MS)
    te = bt[kc]
    S = {"name": name, "t": t, "X": X, "cols": cols, "te": te, "open": np.ones(len(t), bool),
         "fee": float(C.INSTRUMENTS[c.instrument]["fee_bps"]), "ret": {}, "tk_long": {}, "tk_short": {}}
    for H in HORIZONS:
        jx = np.searchsorted(bt, te + H * 1000, side="right") - 1
        jxc = np.clip(jx, 0, len(bt) - 1)
        ok = ent_ok & (jx > k) & ((te + H * 1000) - bt[jxc] <= STALE_MS)
        S["ret"][H] = np.where(ok, np.log(bm[jxc] / bm[kc]) * 1e4, np.nan)
        S["tk_long"][H] = (bb[jxc] - ba[kc]) / bm[kc] * 1e4
        S["tk_short"][H] = (bb[kc] - ba[jxc]) / bm[kc] * 1e4
    rv = X[:, cols.index("rv_bps_w600")].astype(float)
    S["rv"] = np.where(np.isfinite(rv) & (rv > 0), rv, np.nanmedian(rv))
    n_days = len(np.unique(t // 86_400_000))
    log(f"loaded {name}: {len(t):,} open-window rows on {n_days} trading days, {len(cols)} features, fee {S['fee']} bps/side")
    return S


def run_market(mkt):
    spec = MARKETS[mkt]
    syms = {n: load(n) for n in spec["syms"]}
    cols = [c for c in syms[spec["syms"][0]]["cols"] if all(c in s["cols"] for s in syms.values())]
    for s in syms.values():
        if s["cols"] != cols:
            s["X"] = s["X"][:, [s["cols"].index(c) for c in cols]]
            s["cols"] = cols
    arm_cols = {a: np.array([i for i, c in enumerate(cols) if group_of(c) in g]) for a, g in ARMS.items()}
    log(" | ".join(f"{a}: {len(v)} features" for a, v in arm_cols.items()))
    rows, preds = [], []
    for b0, b1 in spec["blocks"]:
        s_ms, e_ms = int(pd.Timestamp(b0, tz="UTC").value // 10**6), int(pd.Timestamp(b1, tz="UTC").value // 10**6)
        for H in HORIZONS:
            pad = H * 1000 + LAT_MS + STALE_MS + 60_000
            ix = {}
            for n, S in syms.items():
                ok = np.isfinite(S["ret"][H])
                t = S["t"]
                avail = np.flatnonzero(ok & (t < s_ms - pad))
                dev_start = t[avail].max() - DEV_DAYS * 86_400_000
                ix[n] = {"train": avail[t[avail] < dev_start - pad], "dev": avail[t[avail] >= dev_start],
                         "test": np.flatnonzero(ok & (t >= s_ms) & (t < e_ms))}
            ytr = np.concatenate([target(syms[n], ix[n]["train"], H) for n in syms])
            ydv = np.concatenate([target(syms[n], ix[n]["dev"], H) for n in syms])
            for arm, ci in arm_cols.items():
                Xtr = np.vstack([syms[n]["X"][ix[n]["train"]][:, ci] for n in syms])
                Xdv = np.vstack([syms[n]["X"][ix[n]["dev"]][:, ci] for n in syms])
                dtr = lgb.Dataset(Xtr, ytr)
                m = lgb.train(PRM, dtr, 3000, valid_sets=[lgb.Dataset(Xdv, ydv, reference=dtr)],
                              callbacks=[lgb.early_stopping(100, verbose=False)])
                it = max(m.best_iteration, 1)
                msg = []
                for n, S in syms.items():
                    I = ix[n]
                    if len(I["test"]) < 300:
                        continue
                    p_dv = m.predict(S["X"][I["dev"]][:, ci], num_iteration=it)
                    p_te = m.predict(S["X"][I["test"]][:, ci], num_iteration=it)
                    r_te = S["ret"][H][I["test"]]
                    di = daily_ic(S["t"][I["test"]] // 86_400_000, p_te, r_te)
                    mv = r_te != 0
                    rec = {"market": mkt, "block": b0, "H": H, "arm": arm, "sym": n, "n_train": len(ytr), "best_iter": it,
                           "n_test": len(p_te), "dev_ic": spearmanr(p_dv, S["ret"][H][I["dev"]]).statistic,
                           "ic": spearmanr(p_te, r_te).statistic, "ic_day_t": di[1], "ic_day_pos": di[2],
                           "dir_auc": roc_auc_score(r_te[mv] > 0, p_te[mv])}
                    for q in QS:
                        g, net = trades(S, I["test"], p_te, float(np.quantile(np.abs(p_dv), 1 - q)), H)
                        rec[f"q{q}_n"], rec[f"q{q}_wins"] = len(g), int((g > 0).sum())
                        rec[f"q{q}_gross_sum"], rec[f"q{q}_net_sum"] = float(g.sum()), float(net.sum())
                    rows.append(rec)
                    preds.append(pl.DataFrame({"market": mkt, "arm": arm, "H": H, "sym": n, "block": b0,
                                               "t": S["t"][I["test"]], "pred": p_te, "ret": r_te}))
                    msg.append(f"{n} IC {rec['ic']:+.3f} AUC {rec['dir_auc']:.3f}")
                log(f"{mkt} {b0} H={H:>4} {arm:<4} train {len(ytr):>7,} it {it:>4} | " + " | ".join(msg))
                del dtr, m, Xtr, Xdv
                gc.collect()
        pd.DataFrame(rows).to_csv(OUT / f"blocks_{mkt}.csv", index=False)
    p = pl.concat(preds)
    p.write_parquet(OUT / f"preds_{mkt}.parquet")
    return pd.DataFrame(rows), p.to_pandas()


def summarise(blocks, preds):
    out = []
    keys = ["market", "arm", "H", "sym"]
    for kv, b in blocks.groupby(keys):
        p = preds[np.logical_and.reduce([preds[k] == v for k, v in zip(keys, kv)])]
        mv = p.ret != 0
        day = p.t // 86_400_000
        di = daily_ic(day.to_numpy(), p.pred.to_numpy(), p.ret.to_numpy())
        r = dict(zip(keys, kv)) | {"n_test": len(p), "days": day.nunique(),
             "ic": spearmanr(p.pred, p.ret).statistic, "ic_day_t": di[1], "ic_day_pos": di[2],
             "dir_auc": roc_auc_score(p.ret[mv] > 0, p.pred[mv]),
             "blocks_ic_pos": f"{(b.ic > 0).sum()}/{len(b)}", "median_iter": b.best_iter.median()}
        for q in QS:
            n = b[f"q{q}_n"].sum()
            r[f"top{q}_n"], r[f"top{q}_hit"] = n, b[f"q{q}_wins"].sum() / n if n else np.nan
            r[f"top{q}_gross"] = b[f"q{q}_gross_sum"].sum() / n if n else np.nan
            r[f"top{q}_net"] = b[f"q{q}_net_sum"].sum() / n if n else np.nan
        out.append(r)
    s = pd.DataFrame(out)
    # pooled crypto rows (all three coins together)
    pool = []
    for (mkt, arm, H), g in s[s.market == "crypto"].groupby(["market", "arm", "H"]):
        p = preds[(preds.market == mkt) & (preds.arm == arm) & (preds.H == H)]
        mv = p.ret != 0
        b = blocks[(blocks.market == mkt) & (blocks.arm == arm) & (blocks.H == H)]
        r = {"market": mkt, "arm": arm, "H": H, "sym": "pooled", "n_test": len(p), "days": (p.t // 86_400_000).nunique(),
             "ic": spearmanr(p.pred, p.ret).statistic, "dir_auc": roc_auc_score(p.ret[mv] > 0, p.pred[mv])}
        for q in QS:
            n = b[f"q{q}_n"].sum()
            r[f"top{q}_n"], r[f"top{q}_hit"] = n, b[f"q{q}_wins"].sum() / n if n else np.nan
            r[f"top{q}_gross"] = b[f"q{q}_gross_sum"].sum() / n if n else np.nan
            r[f"top{q}_net"] = b[f"q{q}_net_sum"].sum() / n if n else np.nan
        pool.append(r)
    return pd.concat([s, pd.DataFrame(pool)], ignore_index=True)


if __name__ == "__main__":
    mkts = sys.argv[1:] or ["crypto", "sp500"]
    allb, allp = [], []
    for mk in mkts:
        b, p = run_market(mk)
        allb.append(b); allp.append(p)
        gc.collect()
    s = summarise(pd.concat(allb), pd.concat(allp))
    s.to_csv(OUT / ("summary_" + "_".join(mkts) + ".csv"), index=False)
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 30)
    log("SUMMARY (train + test = open window 09:30-11:10 NY only)\n" + s.round(3).to_string(index=False))
    log(f"done -> {OUT}")
