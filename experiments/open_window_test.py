"""Does a model trained only on the US open window (09:30-11:10 New York, NYSE trading days) find direction skill there?

Context (2026-11-11): the median 15-20 min move is 2-2.5x larger in this window than all-hours (crypto) and ~4x (SP500),
so the break-even direction AUC falls to ~0.58-0.62 (crypto) / ~0.56 (SP500) when trading the top 10% of signals.
The all-hours walk-forward model (experiments/rolling_pooled_test.py) has IC ~0 inside this window.

Arms (all tested on open-window rows only):
  open     train on open-window rows only (5 s grid)
  session  train on the whole US session 09:30-16:00 (15 s grid), so the model sees more data from similar regimes
Model: LightGBM, PRM (31 leaves) and a small, heavily regularised one (3 leaves), vol-scaled fwd-return target.
Data / label: same as experiments/more_data_test.py (prepared *_long datasets, leak-free label from the first fresh
snapshot >= t + 500 ms, taker fills at the touch, fee from hftlab config). Walk-forward: expanding train, dev = last
28 days of available data (early stopping + |pred| thresholds), test = one calendar month, pad = H + latency + stale + 60 s.
Crypto (BTC + ETH + SOL pooled, one model) and SP500 (own model) are separate runs.

Usage:  PYTHONPATH=. .venv/Scripts/python -m experiments.open_window_test [crypto|sp500 ...]
Output: results/open_window/blocks.csv, summary.csv, run.log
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
from experiments.fwd_return_test import LAT_MS, STALE_MS, PRM, seq_take, daily_ic
from experiments.prep_more_data import cfg as ds_cfg

OUT = C.ROOT / "results" / "open_window"
OUT.mkdir(parents=True, exist_ok=True)
HORIZONS = (300, 600, 1200)
QS = (0.1, 0.02, 0.005)
DEV_DAYS = 28
MODELS = {"lgb31": PRM,
          "lgb3": PRM | {"learning_rate": 0.02, "num_leaves": 3, "min_data_in_leaf": 5000, "lambda_l2": 100,
                         "feature_fraction": 0.3}}
ARMS = {"open": ("lgb31", "lgb3"), "session": ("lgb31",)}
# NYSE full closures and 13:00 early closes inside the data period (2025-09-29 .. 2026-11-04)
HOLIDAYS = {"2025-11-27", "2025-12-25", "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03",
            "2026-05-25", "2026-06-19", "2026-07-03", "2026-09-07"}
EARLY = {"2025-11-28", "2025-12-24"}
ms = lambda s: int(pd.Timestamp(s, tz="UTC").value // 10**6)
MARKETS = {
    "crypto": {"syms": ("BTC", "ETH", "SOL"),
               "blocks": [("2026-01-01", "2026-02-01"), ("2026-02-01", "2026-03-01"), ("2026-04-08", "2026-05-01"),
                          ("2026-05-01", "2026-06-01"), ("2026-06-01", "2026-07-01"), ("2026-07-01", "2026-08-01"),
                          ("2026-08-01", "2026-09-01"), ("2026-09-01", "2026-10-01"), ("2026-10-01", "2026-11-04")]},
    "sp500": {"syms": ("SP500",),
              "blocks": [("2026-06-01", "2026-07-01"), ("2026-07-01", "2026-08-01"), ("2026-08-01", "2026-09-01"),
                         ("2026-09-01", "2026-10-01"), ("2026-10-01", "2026-11-02")]},
}
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def ny_windows(t_ms):
    """(open, session) boolean masks for decision times t_ms: NYSE trading day, 09:30-11:10 / 09:30-close New York."""
    ts = pd.to_datetime(t_ms, unit="ms", utc=True).tz_convert("America/New_York")
    d = ts.strftime("%Y-%m-%d").to_numpy()
    m = (ts.hour * 60 + ts.minute).to_numpy()
    day = (ts.dayofweek < 5) & ~np.isin(d, list(HOLIDAYS))
    close = np.where(np.isin(d, list(EARLY)), 780, 960)
    return day & (m >= 570) & (m < 670), day & (m >= 570) & (m < close)


def load(name):
    """US-session rows of one prepared dataset: 5 s grid inside the open window, 15 s grid in the rest of the session.
    Same row filters as more_data_test.lean_load, plus leak-free returns and taker fills for HORIZONS."""
    c = ds_cfg(name)
    man = D.prepare(c, log=lambda *_: None)
    fdir = C.PREP_DIR / "features" / man["keys"]["features"]
    ldir = C.PREP_DIR / "labels" / man["keys"]["labels"]
    cols = [k for k, w in man["feature_windows"].items() if w <= 1200]
    s_ms, e_ms = man["period"]["start_ms"], man["period"]["end_ms"]
    ts, xs = [], []
    for d in man["days"]:
        fe = pl.read_parquet(fdir / f"{d}.parquet", columns=["t", "since_gap_s", "valid_now"] + cols)
        lb = pl.read_parquet(ldir / f"{d}.parquet", columns=["t", "fwd_valid_1200"])
        assert fe.height == lb.height
        tt = fe["t"].to_numpy()
        op, se = ny_windows(tt)
        grid = (op & (tt % 5000 == 0)) | (se & (tt % 15000 == 0))
        keep = ((tt >= s_ms) & (tt < e_ms) & lb["fwd_valid_1200"].to_numpy() & (tt + 1_200_000 <= e_ms)
                & (fe["since_gap_s"].to_numpy() >= 1200) & fe["valid_now"].to_numpy() & grid)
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
    op, se = ny_windows(t)
    S = {"name": name, "t": t, "X": X, "cols": cols, "te": te, "open": op, "session": se,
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
    log(f"loaded {name}: {len(t):,} US-session rows ({op.sum():,} open-window), {len(man['days'])} days, fee {S['fee']} bps/side")
    return S


def target(S, ix, H):
    return np.clip(S["ret"][H][ix] / (S["rv"][ix] * np.sqrt(H / 3600)), -5, 5)


def trades(S, ix, p, thr, H):
    """One position at a time per symbol, side = sign(pred), taker entry at te, taker exit te + H."""
    o = np.argsort(S["te"][ix], kind="stable")
    ix, p = ix[o], p[o]
    te = S["te"][ix]
    tk = seq_take(te, te + H * 1000, np.abs(p) >= thr)
    side = np.sign(p[tk])
    g = side * S["ret"][H][ix][tk]
    net = np.where(side > 0, S["tk_long"][H][ix][tk], S["tk_short"][H][ix][tk]) - 2 * S["fee"]
    return g, net


def run_market(mkt):
    spec = MARKETS[mkt]
    syms = {n: load(f"{n}_long") for n in spec["syms"]}
    cols = [c for c in syms[spec["syms"][0]]["cols"] if all(c in s["cols"] for s in syms.values())]
    for s in syms.values():
        if s["cols"] != cols:
            s["X"] = s["X"][:, [s["cols"].index(c) for c in cols]]
            s["cols"] = cols
    rows, preds = [], []
    for b0, b1 in spec["blocks"]:
        s_ms, e_ms = ms(b0), ms(b1)
        for H in HORIZONS:
            pad = H * 1000 + LAT_MS + STALE_MS + 60_000
            for arm, models in ARMS.items():
                ix = {}
                for n, S in syms.items():
                    ok = np.isfinite(S["ret"][H])
                    t = S["t"]
                    tr_rows = S["open"] if arm == "open" else (S["session"] & (t % 15000 == 0))
                    avail = np.flatnonzero(ok & tr_rows & (t < s_ms - pad))
                    dev_start = t[avail].max() - DEV_DAYS * 86_400_000
                    ix[n] = {"train": avail[t[avail] < dev_start - pad], "dev": avail[t[avail] >= dev_start],
                             "dev_open": avail[(t[avail] >= dev_start) & S["open"][avail]],
                             "test": np.flatnonzero(ok & S["open"] & (t >= s_ms) & (t < e_ms))}
                Xtr = np.vstack([syms[n]["X"][ix[n]["train"]] for n in syms])
                ytr = np.concatenate([target(syms[n], ix[n]["train"], H) for n in syms])
                Xdv = np.vstack([syms[n]["X"][ix[n]["dev"]] for n in syms])
                ydv = np.concatenate([target(syms[n], ix[n]["dev"], H) for n in syms])
                for mname in models:
                    dtr = lgb.Dataset(Xtr, ytr, free_raw_data=False)
                    m = lgb.train(MODELS[mname], dtr, 3000, valid_sets=[lgb.Dataset(Xdv, ydv, reference=dtr)],
                                  callbacks=[lgb.early_stopping(100, verbose=False)])
                    it = max(m.best_iteration, 1)
                    msg = []
                    for n, S in syms.items():
                        I = ix[n]
                        if len(I["test"]) < 500:
                            continue
                        p_dv = m.predict(S["X"][I["dev_open"]], num_iteration=it)
                        p_te = m.predict(S["X"][I["test"]], num_iteration=it)
                        r_te = S["ret"][H][I["test"]]
                        di = daily_ic(S["t"][I["test"]] // 86_400_000, p_te, r_te)
                        mv = r_te != 0
                        rec = {"market": mkt, "block": b0, "H": H, "arm": arm, "model": mname, "sym": n,
                               "n_train": len(ytr), "best_iter": it, "n_test": len(p_te),
                               "dev_ic": spearmanr(p_dv, S["ret"][H][I["dev_open"]]).statistic,
                               "ic": spearmanr(p_te, r_te).statistic, "ic_day_t": di[1], "ic_day_pos": di[2],
                               "dir_auc": roc_auc_score(r_te[mv] > 0, p_te[mv])}
                        for q in QS:
                            thr = float(np.quantile(np.abs(p_dv), 1 - q))
                            g, net = trades(S, I["test"], p_te, thr, H)
                            rec[f"q{q}_n"], rec[f"q{q}_hit"] = len(g), float((g > 0).mean()) if len(g) else np.nan
                            rec[f"q{q}_gross_sum"], rec[f"q{q}_net_sum"] = float(g.sum()), float(net.sum())
                        rows.append(rec)
                        preds.append(pl.DataFrame({"market": mkt, "arm": arm, "model": mname, "H": H, "sym": n,
                                                   "t": S["t"][I["test"]], "pred": p_te, "ret": r_te}))
                        msg.append(f"{n} IC {rec['ic']:+.3f} AUC {rec['dir_auc']:.3f}")
                    log(f"{mkt} {b0} H={H:>4} {arm:<7} {mname:<5} train {len(ytr):>9,} it {it:>4} | " + " | ".join(msg))
                    del dtr, m
                del Xtr, Xdv
                gc.collect()
            pd.DataFrame(rows).to_csv(OUT / f"blocks_{mkt}.csv", index=False)
    pl.concat(preds).write_parquet(OUT / f"preds_{mkt}.parquet")
    return pd.DataFrame(rows), pl.concat(preds).to_pandas()


def summarise(blocks, preds):
    out = []
    for (mkt, arm, mname, H, sym), b in blocks.groupby(["market", "arm", "model", "H", "sym"]):
        p = preds[(preds.market == mkt) & (preds.arm == arm) & (preds.model == mname) & (preds.H == H) & (preds.sym == sym)]
        mv = p.ret != 0
        r = {"market": mkt, "arm": arm, "model": mname, "H": H, "sym": sym, "n_test": len(p),
             "ic": spearmanr(p.pred, p.ret).statistic, "dir_auc": roc_auc_score(p.ret[mv] > 0, p.pred[mv]),
             "block_ic_mean": b.ic.mean(), "blocks_ic_pos": f"{(b.ic > 0).sum()}/{len(b)}",
             "block_ic_t": b.ic.mean() / (b.ic.std(ddof=1) / np.sqrt(len(b))) if len(b) > 1 else np.nan,
             "median_iter": b.best_iter.median()}
        for q in QS:
            n = b[f"q{q}_n"].sum()
            r[f"top{q}_n"] = n
            r[f"top{q}_gross"] = b[f"q{q}_gross_sum"].sum() / n if n else np.nan
            r[f"top{q}_net"] = b[f"q{q}_net_sum"].sum() / n if n else np.nan
        out.append(r)
    return pd.DataFrame(out)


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
    log("SUMMARY (test = open window 09:30-11:10 NY only)\n" + s.round(3).to_string(index=False))
    log(f"done -> {OUT}")
