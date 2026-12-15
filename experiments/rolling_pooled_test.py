"""Walk-forward check of the pooled BTC + ETH + SOL model (experiments/more_data_test.py arm C) over many test months,
so the 300 / 1200 s skill is not judged on one 6-week holdout.

Data: the prepared *_long datasets (2025-09-29 .. 2026-11-04, provider gap 2026-03-01 .. 04-07), 15 s grid, leak-free
fresh-book forward-return label (first raw snapshot >= t + 500 ms -> + H), vol-scaled target.
For each test block [s, e) and horizon H (expanding window):
  available = rows with t < s - pad          pad = H + latency + stale limit + 60 s (label windows never reach the block)
  dev       = available rows in the last 28 days of available data (early stopping only)
  train     = available rows older than (dev start - pad)
  test      = rows with s <= t < e
Model: LightGBM, 31 leaves, 1000 rows per leaf, lr 0.05 (PRM), all features, one model per (block, H) for all symbols.
Per symbol and block: IC (Spearman), daily IC t, direction AUC, top-q taker trades (threshold = dev quantile of |pred|
of that symbol, spread + 2 x fee). Summary per symbol and H: IC over all out-of-sample rows, mean block IC, blocks with
IC > 0, t-stat across blocks, all OOS trades pooled.

Usage: .venv/Scripts/python -m experiments.rolling_pooled_test
Output: results/rolling_pooled/blocks.csv, summary.csv, preds_H<H>.parquet (sym, t, te, block, pred, ret, tk_long,
tk_short: inputs for the maker-execution simulation), run.log (stdout)
"""
from __future__ import annotations

import gc
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from hftlab import config as C
from experiments.fwd_return_test import LAT_MS, STALE_MS, PRM, seq_take, daily_ic
from experiments.more_data_test import load_symbol, zscore_target, HORIZONS

OUT = C.ROOT / "results" / "rolling_pooled"
OUT.mkdir(parents=True, exist_ok=True)
SYMS = ("BTC", "ETH", "SOL")
ms = lambda s: int(pd.Timestamp(s, tz="UTC").value // 10**6)
BLOCKS = [("2026-01-01", "2026-02-01"), ("2026-02-01", "2026-03-01"), ("2026-04-08", "2026-05-01"),
          ("2026-05-01", "2026-06-01"), ("2026-06-01", "2026-07-01"), ("2026-07-01", "2026-08-01"),
          ("2026-08-01", "2026-09-01"), ("2026-09-01", "2026-10-01"), ("2026-10-01", "2026-11-04")]
DEV_DAYS = 28
QS = (0.02, 0.005)
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def trades(S, ix, p, thr, H):
    """One position at a time, side = sign(pred), entry on the fresh snapshot te, exit te + H."""
    te = S["te"][ix]
    s = np.abs(p) >= thr
    tk = seq_take(te, te + H * 1000, s)
    side = np.sign(p[tk])
    g = side * S["ret"][H][ix][tk]
    net = np.where(side > 0, S["tk_long"][H][ix][tk], S["tk_short"][H][ix][tk]) - 2 * S["fee"]
    return g, net


def run():
    syms = {n: load_symbol(f"{n}_long", "crypto") for n in SYMS}
    cols = [c for c in syms["SOL"]["cols"] if all(c in s["cols"] for s in syms.values())]
    for s in syms.values():
        if s["cols"] != cols:
            s["X"] = s["X"][:, [s["cols"].index(c) for c in cols]]
            s["cols"] = cols
    log(f"{len(cols)} features; blocks {len(BLOCKS)}; horizons {HORIZONS}")
    rows, preds = [], {H: [] for H in HORIZONS}
    for b0, b1 in BLOCKS:
        s_ms, e_ms = ms(b0), ms(b1)
        for H in HORIZONS:
            pad = H * 1000 + LAT_MS + STALE_MS + 60_000
            ix = {}
            for n, S in syms.items():
                ok = np.isfinite(S["ret"][H])
                t = S["t"]
                avail = np.flatnonzero(ok & (t < s_ms - pad))
                t_last = t[avail].max()
                dev_start = t_last - DEV_DAYS * 86_400_000
                ix[n] = {"train": avail[t[avail] < dev_start - pad], "dev": avail[t[avail] >= dev_start],
                         "test": np.flatnonzero(ok & (t >= s_ms) & (t < e_ms))}
            Xtr = np.vstack([syms[n]["X"][ix[n]["train"]] for n in SYMS])
            ytr = np.concatenate([zscore_target(syms[n], ix[n]["train"], H) for n in SYMS])
            Xdv = np.vstack([syms[n]["X"][ix[n]["dev"]] for n in SYMS])
            ydv = np.concatenate([zscore_target(syms[n], ix[n]["dev"], H) for n in SYMS])
            dtr = lgb.Dataset(Xtr, ytr)
            m = lgb.train(PRM, dtr, 3000, valid_sets=[lgb.Dataset(Xdv, ydv, reference=dtr)],
                          callbacks=[lgb.early_stopping(100, verbose=False)])
            it = max(m.best_iteration, 1)
            n_train = len(ytr)
            del Xtr, Xdv, dtr
            gc.collect()
            msg = []
            for n in SYMS:
                S, I = syms[n], ix[n]
                if len(I["test"]) < 1000:
                    continue
                p_dv = m.predict(S["X"][I["dev"]], num_iteration=it)
                p_te = m.predict(S["X"][I["test"]], num_iteration=it)
                r_te = S["ret"][H][I["test"]]
                di = daily_ic(S["t"][I["test"]] // 86_400_000, p_te, r_te)
                mv = r_te != 0
                rec = {"block": b0, "H": H, "sym": n, "n_train": n_train, "best_iter": it, "n_test": len(p_te),
                       "dev_ic": spearmanr(p_dv, S["ret"][H][I["dev"]]).statistic, "ic": spearmanr(p_te, r_te).statistic,
                       "ic_day_t": di[1], "ic_day_pos": di[2], "dir_auc": roc_auc_score(r_te[mv] > 0, p_te[mv])}
                for q in QS:
                    g, net = trades(S, I["test"], p_te, np.quantile(np.abs(p_dv), 1 - q), H)
                    rec[f"q{q}_n"], rec[f"q{q}_gross_sum"], rec[f"q{q}_net_sum"] = len(g), float(g.sum()), float(net.sum())
                    rec[f"q{q}_gross"] = float(g.mean()) if len(g) else np.nan
                    rec[f"q{q}_net"] = float(net.mean()) if len(g) else np.nan
                    rec[f"q{q}_thr"] = float(np.quantile(np.abs(p_dv), 1 - q))
                rows.append(rec)
                preds[H].append(pl.DataFrame({"sym": [n] * len(p_te), "block": [b0] * len(p_te), "t": S["t"][I["test"]],
                                              "te": S["te"][I["test"]], "pred": p_te, "ret": r_te,
                                              "tk_long": S["tk_long"][H][I["test"]], "tk_short": S["tk_short"][H][I["test"]],
                                              "thr_q0.005": [rec["q0.005_thr"]] * len(p_te), "thr_q0.02": [rec["q0.02_thr"]] * len(p_te)}))
                msg.append(f"{n} IC {rec['ic']:+.3f} (t {di[1]:+.1f}) top0.5% n={rec['q0.005_n']} gross {rec['q0.005_gross']:+.1f} net {rec['q0.005_net']:+.1f}")
            log(f"block {b0} H={H:>4}s train {n_train:,} it {it:>4} | " + " | ".join(msg))
            pd.DataFrame(rows).to_csv(OUT / "blocks.csv", index=False)
        gc.collect()
    for H in HORIZONS:
        pl.concat(preds[H]).write_parquet(OUT / f"preds_H{H}.parquet")
    summarise(pd.DataFrame(rows), preds)


def summarise(df, preds):
    out = []
    for H in HORIZONS:
        P = pl.concat(preds[H])
        for n in SYMS:
            d = df[(df.H == H) & (df.sym == n)]
            p = P.filter(pl.col("sym") == n)
            ic_all = spearmanr(p["pred"].to_numpy(), p["ret"].to_numpy()).statistic
            bt = d.ic.mean() / d.ic.std(ddof=1) * np.sqrt(len(d)) if len(d) > 1 else np.nan
            rec = {"H": H, "sym": n, "blocks": len(d), "ic_oos_all": ic_all, "ic_block_mean": d.ic.mean(),
                   "ic_block_min": d.ic.min(), "blocks_ic_pos": int((d.ic > 0).sum()), "ic_block_t": bt}
            for q in QS:
                nn = d[f"q{q}_n"].sum()
                rec[f"q{q}_n"] = int(nn)
                rec[f"q{q}_gross"] = d[f"q{q}_gross_sum"].sum() / nn if nn else np.nan
                rec[f"q{q}_net"] = d[f"q{q}_net_sum"].sum() / nn if nn else np.nan
            out.append(rec)
            log(f"SUMMARY {n} H={H:>4}s: OOS IC {ic_all:+.4f} | block IC mean {rec['ic_block_mean']:+.4f} min {rec['ic_block_min']:+.4f} "
                f"pos {rec['blocks_ic_pos']}/{len(d)} t {bt:+.1f} | top0.5% n={rec['q0.005_n']} gross {rec['q0.005_gross']:+.2f} "
                f"net {rec['q0.005_net']:+.2f} | top2% n={rec['q0.02_n']} gross {rec['q0.02_gross']:+.2f} net {rec['q0.02_net']:+.2f}")
    pd.DataFrame(out).to_csv(OUT / "summary.csv", index=False)


if __name__ == "__main__":
    run()
    log(f"done -> {OUT}")
