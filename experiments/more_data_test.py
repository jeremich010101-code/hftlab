"""Test the four "more data" recommendations on the leak-free forward-return label (experiments/fwd_return_test.py protocol).

Every arm is scored on the SAME fixed holdout and dev windows, so only the training data / model differs:
  crypto: train ... -> 2026-08-12 | dev 2026-08-12 -> 2026-09-23 | holdout 2026-09-23 -> 2026-11-04   (= the original SOL split)
  SP500 : train ... -> 2026-09-10 | dev 2026-09-10 -> 2026-10-06 | holdout 2026-10-06 -> 2026-11-02   (= the original SP500 split)
Purge: rows whose label window (t + H + latency + stale) reaches into the next partition are dropped (60 s embargo).

Arms (target = SOL holdout unless noted)
  A  SOL, train from 2026-04-09 (original, ~125 days)                                  baseline
  B  SOL, train from 2025-09-29 (+ older data, ~250 days; the March 2026 provider gap is simply absent)
  C  pooled BTC + ETH + SOL, train from 2025-09-29 (~3x rows), scored on SOL and also on each symbol's own holdout
  D  SP500, train from 2026-06-22 (original) vs from 2026-04-09 (+ April-June, pre snapshot-interval switch)
  E  simpler models on B and C: LightGBM 3 leaves / 20000 per leaf, and ridge (alpha 1e4) on standardised features;
     plus a "stable" feature subset that drops the snapshot-cadence features (n_snap, n_l1chg, churn, book age) that
     shift at the June 2026 snapshot-interval switch (memory snapshot-interval-shift).
Horizons 60 / 300 / 1200 s. All rows on a 15 s decision grid (RAM; neighbouring 5 s rows are near-duplicates). Model selection uses dev only; holdout numbers are reported for every arm (no picking).
Metrics: holdout IC (Spearman), daily IC t-stat, direction AUC, rel. L2 vs train-mean, top-q taker trades (spread + 2 x fee).

Usage: .venv/Scripts/python -m experiments.more_data_test [crypto] [sp500]
Output: results/more_data/results.csv, run.log (stdout)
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
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score

from hftlab import config as C
from hftlab import dataset as D
from hftlab import market as M
from experiments.fwd_return_test import LAT_MS, STALE_MS, PRM, seq_take, daily_ic
from experiments.prep_more_data import cfg as ds_cfg

OUT = C.ROOT / "results" / "more_data"
OUT.mkdir(parents=True, exist_ok=True)
HORIZONS = (60, 300, 1200)
GRID_S = 15            # every row (train, dev, holdout) on a 15 s decision grid to fit 3 symbols x ~363 days in RAM
QS = (0.02, 0.005)
ms = lambda s: int(pd.Timestamp(s, tz="UTC").value // 10**6)
SPLITS = {"crypto": (ms("2026-08-12"), ms("2026-09-23"), ms("2026-11-04")),
          "sp500": (ms("2026-09-10"), ms("2026-10-06"), ms("2026-11-02"))}
UNSTABLE = ("n_snap_", "n_l1chg_", "db_churn_", "book_age_s", "feed_lag_s")
MODELS = {"lgb31": PRM,
          "lgb3": PRM | {"learning_rate": 0.02, "num_leaves": 3, "min_data_in_leaf": 20000, "lambda_l2": 100, "feature_fraction": 0.3},
          "ridge": None}
T0 = time.time()
RESULTS = []


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def lean_load(man: dict, horizon_s: int, lookback_s: int):
    """Same rows as dataset.load_dataset (in period, valid label window for horizon_s, fresh book, >= lookback_s of
    history, on the GRID_S decision grid) but filtered per day while reading, as float32 (load_dataset materialises
    every 5 s row in float64 first, which does not fit for 3 symbols x 363 days)."""
    fdir = C.PREP_DIR / "features" / man["keys"]["features"]
    ldir = C.PREP_DIR / "labels" / man["keys"]["labels"]
    cols = [c for c, w in man["feature_windows"].items() if w <= lookback_s]
    s_ms, e_ms = man["period"]["start_ms"], man["period"]["end_ms"]
    ts, xs = [], []
    for d in man["days"]:
        fe = pl.read_parquet(fdir / f"{d}.parquet", columns=["t", "since_gap_s", "valid_now"] + cols)
        lb = pl.read_parquet(ldir / f"{d}.parquet", columns=["t", f"fwd_valid_{horizon_s}"])
        assert fe.height == lb.height
        tt = fe["t"].to_numpy()
        keep = ((tt >= s_ms) & (tt < e_ms) & lb[f"fwd_valid_{horizon_s}"].to_numpy() & (tt + horizon_s * 1000 <= e_ms)
                & (fe["since_gap_s"].to_numpy() >= lookback_s) & fe["valid_now"].to_numpy() & (tt % (GRID_S * 1000) == 0))
        f = fe.filter(pl.Series(keep))
        ts.append(f["t"].to_numpy())
        xs.append(f.select(cols).to_numpy().astype(np.float32))
    return np.concatenate(ts), cols, np.vstack(xs)


def load_symbol(name: str, split: str) -> dict:
    """Features, times and leak-free forward returns (all horizons) for one prepared dataset."""
    c = ds_cfg(name)
    man = D.prepare(c, log=lambda *_: None)
    t, cols, X = lean_load(man, 1200, 1200)
    avail = set(M.raw_days(inst=c.instrument))
    b = pl.concat([D._top_of_book(c, d) for d in man["days"] if d in avail]).unique("t", keep="last", maintain_order=True).sort("t")
    bt, bb, ba = b["t"].to_numpy().astype(np.int64), b["bid"].to_numpy(), b["ask"].to_numpy()
    bm = (bb + ba) / 2
    k = np.maximum(np.searchsorted(bt, t + LAT_MS, side="left"), np.searchsorted(bt, t, side="right"))
    kc = np.clip(k, 0, len(bt) - 1)
    ent_ok = (k < len(bt)) & (bt[kc] - (t + LAT_MS) <= STALE_MS)
    te = bt[kc]
    out = {"name": name, "inst": c.instrument, "t": t, "X": X, "cols": cols, "te": te,
           "fee": float(C.INSTRUMENTS[c.instrument]["fee_bps"]), "ret": {}, "tk_long": {}, "tk_short": {}}
    for H in HORIZONS:
        jx = np.searchsorted(bt, te + H * 1000, side="right") - 1
        jxc = np.clip(jx, 0, len(bt) - 1)
        ok = ent_ok & (jx > k) & ((te + H * 1000) - bt[jxc] <= STALE_MS)
        out["ret"][H] = np.where(ok, np.log(bm[jxc] / bm[kc]) * 1e4, np.nan)
        out["tk_long"][H] = (bb[jxc] - ba[kc]) / bm[kc] * 1e4
        out["tk_short"][H] = (bb[kc] - ba[jxc]) / bm[kc] * 1e4
    t1, t2, t3 = SPLITS[split]
    pad = max(HORIZONS) * 1000 + LAT_MS + STALE_MS + 60_000
    part = np.full(len(t), "", dtype=object)
    part[t < t1 - pad] = "train"
    part[(t >= t1) & (t < t2 - pad)] = "dev"
    part[(t >= t2) & (t < t3 - pad)] = "ho"
    out["part"] = part
    rv = X[:, cols.index("rv_bps_w600")].astype(float)
    out["rv"] = np.where(np.isfinite(rv) & (rv > 0), rv, np.nanmedian(rv))
    log(f"loaded {name}: {len(t):,} rows, {len(man['days'])} days; train {np.sum(part == 'train'):,} dev {np.sum(part == 'dev'):,} "
        f"holdout {np.sum(part == 'ho'):,}; first {pd.to_datetime(t[0], unit='ms').date()}")
    return out


def rows_for(S, seg, H, start_ms=None):
    m = (S["part"] == seg) & np.isfinite(S["ret"][H])
    if seg == "train":
        if start_ms is not None:
            m &= S["t"] >= start_ms
    return np.flatnonzero(m)


def zscore_target(S, ix, H):
    return np.clip(S["ret"][H][ix] / (S["rv"][ix] * np.sqrt(H / 3600)), -5, 5)


def xsel(S, ix, cols):
    """Rows ix and the named feature columns of a symbol, as float32 (copies only the selected rows)."""
    A = S["X"][ix]
    if cols == S["cols"]:
        return A
    return A[:, [S["cols"].index(c) for c in cols]]


def fit_predict(model, cols, train_sets, H, eval_sets):
    """train_sets: [(S, ix)], eval_sets: {key: (S, ix)}. Dev for early stopping = eval_sets['dev'] (list of (S, ix))."""
    Xtr = np.vstack([xsel(S, ix, cols) for S, ix in train_sets])
    ytr = np.concatenate([zscore_target(S, ix, H) for S, ix in train_sets])
    devs = eval_sets["dev"]
    Xdv = np.vstack([xsel(S, ix, cols) for S, ix in devs])
    ydv = np.concatenate([zscore_target(S, ix, H) for S, ix in devs])
    if model == "ridge":
        med = np.nanmedian(Xtr, 0)
        med = np.where(np.isfinite(med), med, 0)
        def prep(A):
            A = np.where(np.isfinite(A), A, med)
            return A
        Ztr = prep(Xtr)
        mu, sd = Ztr.mean(0), Ztr.std(0)
        sd[sd == 0] = 1
        tf = lambda A: np.clip((prep(A) - mu) / sd, -5, 5)
        r = Ridge(alpha=1e4).fit(tf(Xtr), ytr)
        pred = lambda A: r.predict(tf(A))
        it = 0
    else:
        dtr = lgb.Dataset(Xtr, ytr)
        m = lgb.train(MODELS[model], dtr, 3000, valid_sets=[lgb.Dataset(Xdv, ydv, reference=dtr)],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        it = max(m.best_iteration, 1)
        pred = lambda A: m.predict(A, num_iteration=it)
    out = {k: [pred(xsel(S, ix, cols)) for S, ix in v] for k, v in eval_sets.items()}
    del Xtr, Xdv
    gc.collect()
    return out, it, len(ytr)


def score(arm, target, S, H, p_dv, ix_dv, p_ho, ix_ho, model, it, n_train, feats):
    ret = S["ret"][H]
    r_dv, r_ho = ret[ix_dv], ret[ix_ho]
    day = S["t"][ix_ho] // 86_400_000
    di = daily_ic(day, p_ho, r_ho)
    z_ho = zscore_target(S, ix_ho, H)
    mv = r_ho != 0
    rec = {"arm": arm, "target": target, "H": H, "model": model, "features": feats, "n_train": n_train, "best_iter": it,
           "dev_ic": spearmanr(p_dv, r_dv).statistic, "ho_ic": spearmanr(p_ho, r_ho).statistic,
           "ho_ic_day_t": di[1], "ho_ic_day_pos": di[2], "ho_dir_auc": roc_auc_score(r_ho[mv] > 0, p_ho[mv]),
           "ho_rel_l2": float(np.mean((z_ho - p_ho) ** 2) / np.mean((z_ho - z_ho.mean()) ** 2))}
    te = S["te"][ix_ho]
    for q in QS:
        thr = np.quantile(np.abs(p_dv), 1 - q)
        s = np.abs(p_ho) >= thr
        tk = seq_take(te, te + H * 1000, s)
        side = np.sign(p_ho[tk])
        g = side * r_ho[tk]
        tkr = np.where(side > 0, S["tk_long"][H][ix_ho][tk], S["tk_short"][H][ix_ho][tk])
        rec[f"q{q}_n"] = len(tk)
        rec[f"q{q}_gross"] = float(g.mean()) if len(tk) else np.nan
        rec[f"q{q}_se"] = float(g.std(ddof=1) / np.sqrt(len(tk))) if len(tk) > 1 else np.nan
        rec[f"q{q}_net"] = float(tkr.mean() - 2 * S["fee"]) if len(tk) else np.nan
    RESULTS.append(rec)
    log(f"{arm:<14} {target:<5} H={H:>4}s {model:<5} {feats:<6} n_train {n_train:>9,} it {it:>4} | IC dev {rec['dev_ic']:+.4f} "
        f"ho {rec['ho_ic']:+.4f} (t={di[1]:+.1f}) dirAUC {rec['ho_dir_auc']:.4f} relL2 {rec['ho_rel_l2']:.4f} | top0.5% "
        f"n={rec['q0.005_n']} gross {rec['q0.005_gross']:+.2f}±{rec['q0.005_se']:.2f} net {rec['q0.005_net']:+.2f}")
    pd.DataFrame(RESULTS).to_csv(OUT / "results.csv", index=False)


def run_crypto():
    syms = {n: load_symbol(f"{n}_long", "crypto") for n in ("SOL", "BTC", "ETH")}
    cols_all = [c for c in syms["SOL"]["cols"] if all(c in s["cols"] for s in syms.values())]
    for s in syms.values():                     # same column order for every symbol
        if s["cols"] != cols_all:
            s["X"] = xsel(s, slice(None), cols_all)
            s["cols"] = cols_all
    cols_stable = [c for c in cols_all if not c.startswith(UNSTABLE)]
    log(f"features: all {len(cols_all)}, stable {len(cols_stable)}")
    sol = syms["SOL"]
    orig_start = ms("2026-04-09")
    for H in HORIZONS:
        dv, ho = rows_for(sol, "dev", H), rows_for(sol, "ho", H)
        ev = {"dev": [(sol, dv)], "ho": [(sol, ho)]}
        # A / B, three model sizes, all features
        for arm, start in (("A_sol_orig", orig_start), ("B_sol_long", None)):
            for model in MODELS:
                p, it, n = fit_predict(model, cols_all, [(sol, rows_for(sol, "train", H, start))], H, ev)
                score(arm, "SOL", sol, H, p["dev"][0], dv, p["ho"][0], ho, model, it, n, "all")
        # B with stable features (regime-robust)
        for model in ("lgb31", "lgb3"):
            p, it, n = fit_predict(model, cols_stable, [(sol, rows_for(sol, "train", H))], H, ev)
            score("B_sol_long", "SOL", sol, H, p["dev"][0], dv, p["ho"][0], ho, model, it, n, "stable")
        # C pooled: dev = pooled dev of all three (early stopping), evaluated on each symbol's own dev/holdout
        trs = [(s, rows_for(s, "train", H)) for s in syms.values()]
        ev_c = {"dev": [(s, rows_for(s, "dev", H)) for s in syms.values()],
                "ho": [(s, rows_for(s, "ho", H)) for s in syms.values()]}
        for model, feats in (("lgb31", "all"), ("lgb3", "all"), ("ridge", "all"), ("lgb31", "stable"), ("lgb3", "stable")):
            p, it, n = fit_predict(model, cols_all if feats == "all" else cols_stable, trs, H, ev_c)
            for i, s in enumerate(syms.values()):
                score("C_pooled", s["inst"], s, H, p["dev"][i], ev_c["dev"][i][1], p["ho"][i], ev_c["ho"][i][1], model, it, n, feats)
        # single-symbol long baselines for BTC / ETH (to compare pooled vs own-data on those symbols)
        for s in (syms["BTC"], syms["ETH"]):
            d2, h2 = rows_for(s, "dev", H), rows_for(s, "ho", H)
            p, it, n = fit_predict("lgb31", cols_all, [(s, rows_for(s, "train", H))], H, {"dev": [(s, d2)], "ho": [(s, h2)]})
            score("B_own_long", s["inst"], s, H, p["dev"][0], d2, p["ho"][0], h2, "lgb31", it, n, "all")
        gc.collect()


def run_sp500():
    sp = load_symbol("SP500_long", "sp500")
    cols_all = sp["cols"]
    cols_stable = [c for c in cols_all if not c.startswith(UNSTABLE)]
    for H in HORIZONS:
        dv, ho = rows_for(sp, "dev", H), rows_for(sp, "ho", H)
        ev = {"dev": [(sp, dv)], "ho": [(sp, ho)]}
        for arm, start in (("D_sp_orig", ms("2026-06-22")), ("D_sp_long", None)):
            for model in MODELS:
                p, it, n = fit_predict(model, cols_all, [(sp, rows_for(sp, "train", H, start))], H, ev)
                score(arm, "SP500", sp, H, p["dev"][0], dv, p["ho"][0], ho, model, it, n, "all")
            for model in ("lgb31", "lgb3"):
                p, it, n = fit_predict(model, cols_stable, [(sp, rows_for(sp, "train", H, start))], H, ev)
                score(arm, "SP500", sp, H, p["dev"][0], dv, p["ho"][0], ho, model, it, n, "stable")
        gc.collect()


if __name__ == "__main__":
    which = sys.argv[1:] or ["crypto", "sp500"]
    if "crypto" in which:
        run_crypto()
        gc.collect()
    if "sp500" in which:
        run_sp500()
    log(f"done -> {OUT}")
