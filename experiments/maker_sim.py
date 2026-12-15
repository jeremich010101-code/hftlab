"""Maker-execution simulation on the out-of-sample predictions of experiments/rolling_pooled_test.py (no retraining).

Question: the pooled model has real but small skill; can passive (limit-order) entries make it pay where taker entries
cannot?

Signal: |pred| >= the block's dev-quantile threshold (top 2 % or top 0.5 % of that symbol's dev predictions);
side = sign(pred); one position at a time per symbol.
Entry (maker): at the fresh snapshot te (first book snapshot >= t + 500 ms) post a limit order
  long  at the best bid of that snapshot (or bid - offset ticks),  short at the best ask (or ask + offset).
  Fill rule (conservative, trade-tape based; the book is MBP and 5 s thinned, so queue position is unknown):
    long fills at the first trade in (te, te + wait] with price STRICTLY BELOW the limit (or <= limit when
    fill_at_touch=True, optimistic: assumes we were at the front of the queue).
    Short mirrors it (trade price strictly above the limit).
  Unfilled after `wait` seconds -> cancelled, no trade (the signal is skipped).
Exit: time exit at fill time + H, at the mid of the last snapshot <= that time, then
  exit = taker (cross the spread: sell at bid / buy at ask, taker fee) or maker-optimistic (exit at mid, maker fee;
  an upper bound, real passive exits also face adverse selection).
Fees per side (Hyperliquid base tier, from the docs as of 2026-11-03; verify before use): taker 4.5 bps, maker 1.5 bps.

Reported per (H, signal quantile, wait, offset, fill rule): fill rate, trades, gross mid-to-mid return after fill,
net = (exit price - entry price) signed - fees, and the adverse-selection gap:
  mean signed return of FILLED signals vs ALL signals (from the decision snapshot). If fills happen mostly when the
  price moves against us, filled trades earn less than the signal average.

Usage: .venv/Scripts/python -m experiments.maker_sim
Output: results/maker_sim/results.csv, run.log (stdout)
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import polars as pl

from hftlab import config as C
from hftlab import dataset as D
from hftlab import market as M
from experiments.prep_more_data import cfg as ds_cfg

IN = C.ROOT / "results" / "rolling_pooled"
OUT = C.ROOT / "results" / "maker_sim"
OUT.mkdir(parents=True, exist_ok=True)
SYMS = ("BTC", "ETH", "SOL")
HORIZONS = (60, 300, 1200)
TAKER, MAKER = 4.5, 1.5
WAITS_S = (5, 30, 120)
OFFSETS_BPS = (0.0, 1.0, 3.0)        # post this many bps behind the touch (passive side)
STALE_MS = 30_000
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def load_market(sym: str, days: list[str]):
    c = ds_cfg(f"{sym}_long")
    avail = set(M.raw_days(inst=sym))
    b = pl.concat([D._top_of_book(c, d) for d in days if d in avail]).unique("t", keep="last", maintain_order=True).sort("t")
    tr = []
    for d in days:
        if d in avail:
            M.ensure_clean_day(d, log=lambda *_: None, inst=sym)
            tr.append(M.load_day(d, "trades", sym).select(pl.col("t_rx").alias("t"), "price"))
    tr = pl.concat(tr).sort("t")
    return (b["t"].to_numpy().astype(np.int64), b["bid"].to_numpy(), b["ask"].to_numpy(),
            tr["t"].to_numpy().astype(np.int64), tr["price"].to_numpy())


def first_cross(tt, tp, t0, t1, limit, side, at_touch):
    """Index of the first trade in (t0, t1] through the limit (long: price < limit), or -1."""
    lo = np.searchsorted(tt, t0, side="right")
    hi = np.searchsorted(tt, t1, side="right")
    seg = tp[lo:hi]
    if side > 0:
        hit = seg <= limit if at_touch else seg < limit
    else:
        hit = seg >= limit if at_touch else seg > limit
    j = np.flatnonzero(hit)
    return lo + j[0] if len(j) else -1


def simulate(P: pd.DataFrame, mk, H, qcol, wait_s, off_bps, at_touch):
    bt, bb, ba, tt, tp = mk
    bm = (bb + ba) / 2
    sig = P[np.abs(P.pred) >= P[qcol]].sort_values("te")
    busy = -1
    n_sig = n_fill = 0
    rec_all, rec_fill, net_tk, net_mk, gross = [], [], [], [], []
    for te, pred, ret in zip(sig.te.to_numpy(), sig.pred.to_numpy(), sig.ret.to_numpy()):
        if te < busy:
            continue
        k = np.searchsorted(bt, te, side="right") - 1
        if k < 0 or te - bt[k] > STALE_MS:
            continue
        side = 1 if pred > 0 else -1
        n_sig += 1
        rec_all.append(side * ret)
        limit = bb[k] * (1 - off_bps / 1e4) if side > 0 else ba[k] * (1 + off_bps / 1e4)
        j = first_cross(tt, tp, te, te + wait_s * 1000, limit, side, at_touch)
        if j < 0:
            busy = te + wait_s * 1000             # order was working; signal consumed
            continue
        tf = tt[j]
        kx = np.searchsorted(bt, tf + H * 1000, side="right") - 1
        kf = np.searchsorted(bt, tf, side="right") - 1
        if kx <= kf or tf + H * 1000 - bt[kx] > STALE_MS:
            busy = tf + H * 1000
            continue
        n_fill += 1
        rec_fill.append(side * ret)
        exit_tk = bb[kx] if side > 0 else ba[kx]
        gross.append(side * np.log(bm[kx] / bm[kf]) * 1e4)
        net_tk.append(side * (exit_tk - limit) / limit * 1e4 - MAKER - TAKER)
        net_mk.append(side * (bm[kx] - limit) / limit * 1e4 - 2 * MAKER)
        busy = tf + H * 1000
    se = lambda x: float(np.std(x, ddof=1) / np.sqrt(len(x))) if len(x) > 1 else np.nan
    return {"n_signals": n_sig, "n_fills": n_fill, "fill_rate": n_fill / n_sig if n_sig else np.nan,
            "sig_ret_all": float(np.mean(rec_all)) if rec_all else np.nan,
            "sig_ret_filled": float(np.mean(rec_fill)) if rec_fill else np.nan,
            "gross_mid_after_fill": float(np.mean(gross)) if gross else np.nan,
            "net_maker_in_taker_out": float(np.mean(net_tk)) if net_tk else np.nan, "net_mt_se": se(net_tk),
            "net_maker_both_optimistic": float(np.mean(net_mk)) if net_mk else np.nan, "net_mm_se": se(net_mk)}


def run():
    rows = []
    preds = {H: pl.read_parquet(IN / f"preds_H{H}.parquet").to_pandas() for H in HORIZONS}
    t_all = np.concatenate([p.t.to_numpy() for p in preds.values()])
    days = pd.date_range(pd.to_datetime(t_all.min(), unit="ms").normalize(),
                         pd.to_datetime(t_all.max(), unit="ms").normalize() + pd.Timedelta(days=1)).strftime("%Y-%m-%d").tolist()
    for sym in SYMS:
        mk = load_market(sym, days)
        log(f"{sym}: {len(mk[0]):,} snapshots, {len(mk[3]):,} trades")
        for H in HORIZONS:
            P = preds[H][preds[H].sym == sym]
            for qcol in ("thr_q0.02", "thr_q0.005"):
                for wait_s in WAITS_S:
                    for off in OFFSETS_BPS:
                        for at_touch in (False, True):
                            r = simulate(P, mk, H, qcol, wait_s, off, at_touch)
                            r |= {"sym": sym, "H": H, "q": qcol[4:], "wait_s": wait_s, "offset_bps": off, "fill_at_touch": at_touch}
                            rows.append(r)
                            if off == 0.0 and wait_s == 30:
                                log(f"{sym} H={H:>4}s {qcol[4:]:>6} wait {wait_s:>3}s off {off} touch={at_touch!s:5}: fills "
                                    f"{r['n_fills']}/{r['n_signals']} ({r['fill_rate']:.0%}) | signal ret all {r['sig_ret_all']:+.2f} "
                                    f"filled {r['sig_ret_filled']:+.2f} | gross after fill {r['gross_mid_after_fill']:+.2f} | net "
                                    f"maker-in/taker-out {r['net_maker_in_taker_out']:+.2f}±{r['net_mt_se']:.2f}, maker-both "
                                    f"{r['net_maker_both_optimistic']:+.2f}±{r['net_mm_se']:.2f}")
            pd.DataFrame(rows).to_csv(OUT / "results.csv", index=False)


if __name__ == "__main__":
    run()
    log(f"done -> {OUT}")
