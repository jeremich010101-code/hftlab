"""Fixed take-profit / stop brackets on the out-of-sample walk-forward predictions (experiments/rolling_pooled_test.py),
no retraining. Answers: does a target + stop turn the pooled model's small directional edge into profit, where a pure
time exit did not?

Signals: |pred| >= the block's dev-quantile threshold (top 2 % or top 0.5 %), side = sign(pred), one position at a time
per symbol (the next signal is taken only after the previous trade has exited).
Trade (taker, leak-free): entry on the fresh snapshot te (first raw snapshot >= t + 500 ms): long buys at its ask,
short sells at its bid. Exit = hftlab.labels.bracket_outcome on the raw top-of-book (5 s snapshots):
  long : TP when a later bid > entry x (1 + d), SL when a later bid <= entry x (1 - k d), else time exit at te + H
         at the bid of the last snapshot <= te + H.          Short mirrors it on the ask.
  Fills at the triggering snapshot's touch (no depth walk; one snapshot can't trigger both). Fee 4.5 bps per side
  taker; also shown with a maker entry (1.5 + 4.5) for reference (that ignores maker fill risk / adverse selection,
  see experiments/maker_sim.py, so it is an upper bound).
Grid: H {300, 1200} s x d {5, 10, 15, 20, 30} bps x k {0.5, 1, 2, none} x signal {top 2 %, top 0.5 %}.
Control: the same signal times with RANDOM direction (seeded), same bracket -> isolates the model's directional skill
from the bracket shape (a bracket alone can't create an edge; it only reshapes the payoff).

Usage: .venv/Scripts/python -m experiments.bracket_on_preds
Output: results/bracket_preds/results.csv, run.log (stdout)
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import polars as pl

from hftlab import config as C
from hftlab import dataset as D
from hftlab import market as M
from hftlab.labels import BracketBook, bracket_outcome, OUT_TP, OUT_SL
from experiments.prep_more_data import cfg as ds_cfg

IN = C.ROOT / "results" / "rolling_pooled"
OUT = C.ROOT / "results" / "bracket_preds"
SYMS = ("BTC", "ETH", "SOL")
HORIZONS = (300, 1200)
TARGETS = (5, 10, 15, 20, 30)
STOPS = (0.5, 1.0, 2.0, None)
QS = ("q0.02", "q0.005")
TAKER, MAKER = 4.5, 1.5
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def book_for(sym, days):
    c = ds_cfg(f"{sym}_long")
    avail = set(M.raw_days(inst=sym))
    b = pl.concat([D._top_of_book(c, d) for d in days if d in avail]).unique("t", keep="last", maintain_order=True).sort("t")
    return BracketBook(b["t"].to_numpy(), b["bid"].to_numpy(), b["ask"].to_numpy())


def take_sequential(te, side, book, H, d, k):
    """One position at a time: walk signals in time order, simulate each, skip signals before the previous exit."""
    n = len(te)
    res_out, res_g, idx = [], [], []
    busy = -1
    j_entry = np.searchsorted(book.t, te, side="right") - 1      # te IS a snapshot time
    for i in range(n):
        if te[i] < busy:
            continue
        s = int(side[i])
        ref = book.ask[j_entry[i]] if s > 0 else book.bid[j_entry[i]]
        r = bracket_outcome(book, te[i:i + 1], np.array([ref]), H * 1000, d, k, s)
        o = int(r["outcome"][0])
        if o < 0 or not np.isfinite(r["gross_bps"][0]):
            continue
        res_out.append(o)
        res_g.append(float(r["gross_bps"][0]))
        idx.append(i)
        busy = book.t[int(r["i_exit"][0])]
    return np.array(res_out, int), np.array(res_g), np.array(idx, int)


def stats(out, g, fee_rt):
    n = len(g)
    if n == 0:
        return {"n": 0}
    net = g - fee_rt
    return {"n": n, "tp_rate": float((out == OUT_TP).mean()), "sl_rate": float((out == OUT_SL).mean()),
            "gross": float(g.mean()), "gross_se": float(g.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan,
            "net": float(net.mean()), "hit": float((g > 0).mean())}


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    rng = np.random.default_rng(7)
    preds = {H: pl.read_parquet(IN / f"preds_H{H}.parquet").to_pandas() for H in HORIZONS}
    t_all = np.concatenate([p.t.to_numpy() for p in preds.values()])
    days = pd.date_range(pd.to_datetime(t_all.min(), unit="ms").normalize() - pd.Timedelta(days=1),
                         pd.to_datetime(t_all.max(), unit="ms").normalize() + pd.Timedelta(days=1)).strftime("%Y-%m-%d").tolist()
    for sym in SYMS:
        book = book_for(sym, days)
        log(f"{sym}: {len(book.t):,} snapshots")
        for H in HORIZONS:
            P = preds[H][preds[H].sym == sym]
            for q in QS:
                S = P[np.abs(P.pred) >= P[f"thr_{q}"]].sort_values("te")
                te = S.te.to_numpy().astype(np.int64)
                side = np.sign(S.pred.to_numpy())
                rnd = rng.choice([-1.0, 1.0], len(te))
                for d in TARGETS:
                    for k in STOPS:
                        o, g, _ = take_sequential(te, side, book, H, d, k)
                        oc, gc, _ = take_sequential(te, rnd, book, H, d, k)
                        a = stats(o, g, 2 * TAKER)
                        c = stats(oc, gc, 2 * TAKER)
                        rec = {"sym": sym, "H": H, "q": q, "target_bps": d, "stop_mult": k if k is not None else "none",
                               **a, "net_maker_entry": a.get("gross", np.nan) - TAKER - MAKER,
                               "rand_n": c["n"], "rand_gross": c.get("gross", np.nan), "rand_gross_se": c.get("gross_se", np.nan),
                               "edge_vs_random": a.get("gross", np.nan) - c.get("gross", np.nan)}
                        rows.append(rec)
                        log(f"{sym} H={H:>4}s {q:>6} d={d:>2} k={str(k):>4}: n={a['n']:>5} tp {a.get('tp_rate', 0):.2f} sl "
                            f"{a.get('sl_rate', 0):.2f} gross {a.get('gross', np.nan):+.2f}±{a.get('gross_se', np.nan):.2f} "
                            f"(random {rec['rand_gross']:+.2f}) net taker {a.get('net', np.nan):+.2f} maker-in {rec['net_maker_entry']:+.2f}")
                pd.DataFrame(rows).to_csv(OUT / "results.csv", index=False)


if __name__ == "__main__":
    run()
    log(f"done -> {OUT}")
