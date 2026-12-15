"""Fixed target + stop brackets on the pooled BTC + ETH + SOL walk-forward predictions (experiments/rolling_pooled_test.py:
one LightGBM per month x H, expanding train from 2025-09-29, 9 out-of-sample months Jan..Oct 2026), with a MAKER entry
and TAKER exits. No retraining: the saved out-of-sample predictions are reused.

Signal: |pred| >= the block's dev-quantile threshold (top 2 % / top 0.5 % of that symbol's dev predictions),
side = sign(pred), one position at a time per symbol. Prediction horizon H = bracket time limit (300 s or 1200 s).

Entry modes (all start from the fresh snapshot te = first raw snapshot >= t + 500 ms, leak-free):
  taker        buy at ask(te) / sell at bid(te), taker fee                                          (reference)
  maker_ideal  limit at bid(te) / ask(te), assumed filled immediately, maker fee     (upper bound, no fill risk)
  maker_touch  limit at bid(te) / ask(te); filled at the first trade in (te, te+wait] at or through the limit
               (optimistic: front of the queue)
  maker_thru   same, but the trade must be strictly through the limit (conservative: queue position unknown)
  Unfilled after `wait` -> cancelled, no trade; the symbol is blocked while the order works.
Exit (taker, hftlab.labels.bracket_outcome on the 5 s top-of-book, starting after the fill):
  long : TP when a later bid > entry x (1 + d), SL when a later bid <= entry x (1 - k d), else time exit at
         fill + H at the bid of the last snapshot. Fills at the triggering snapshot's touch. Short mirrors it on the ask.
Fees per side (Hyperliquid tier 0): maker 1.5, taker 4.5 bps -> maker entry + taker exit = 6 bps, taker both = 9 bps.
gross = signed (exit price / entry price - 1) in bps (spread effects included, fees excluded); net = gross - fees.
Control: the same signal times with a RANDOM side through the same entry / fill / bracket simulation.
Direction: hit rate of side vs the mid move over H (from te) at the traded signals, and TP share among TP/SL exits.

Usage: .venv/Scripts/python -u -m experiments.bracket_maker_preds
Output: results/bracket_maker/results.csv, run.log (stdout)
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import polars as pl

from hftlab import config as C
from hftlab.labels import BracketBook, bracket_outcome, OUT_TP, OUT_SL, OUT_TIME
from experiments.maker_sim import load_market

IN = C.ROOT / "results" / "rolling_pooled"
OUT = C.ROOT / "results" / "bracket_maker"
SYMS = ("BTC", "ETH", "SOL")
HORIZONS = (300, 1200)
TARGETS = (5, 10, 15, 20, 30)
STOPS = (0.5, 1.0, 2.0)
QS = ("q0.02", "q0.005")
WAITS_S = (10, 60)
TAKER, MAKER = 4.5, 1.5
STALE_MS = 30_000
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def entries(te, side, mk, mode, wait_s):
    """Per signal: fill time (-1 = no fill), entry price, order end time (when the symbol is free again if unfilled)."""
    bt, bb, ba, tt, tp = mk
    k = np.searchsorted(bt, te, side="right") - 1          # te is a snapshot time
    ok = (k >= 0) & (te - bt[np.clip(k, 0, None)] <= STALE_MS)
    kc = np.clip(k, 0, None)
    n = len(te)
    if mode == "taker":
        return np.where(ok, te, -1), np.where(side > 0, ba[kc], bb[kc]), te
    limit = np.where(side > 0, bb[kc], ba[kc])
    if mode == "maker_ideal":
        return np.where(ok, te, -1), limit, te
    tf = np.full(n, -1, np.int64)
    lo = np.searchsorted(tt, te, side="right")
    hi = np.searchsorted(tt, te + wait_s * 1000, side="right")
    touch = mode == "maker_touch"
    for i in np.flatnonzero(ok):
        seg = tp[lo[i]:hi[i]]
        if side[i] > 0:
            hit = seg <= limit[i] if touch else seg < limit[i]
        else:
            hit = seg >= limit[i] if touch else seg > limit[i]
        j = np.flatnonzero(hit)
        if len(j):
            tf[i] = tt[lo[i] + j[0]]
    return tf, limit, te + wait_s * 1000


def brackets(book, tf, ref, side, H, d, k):
    """Vectorised bracket outcome for every filled signal: outcome, gross bps, exit time."""
    n = len(tf)
    out = np.full(n, -1, np.int8)
    g = np.full(n, np.nan)
    tx = np.full(n, -1, np.int64)
    for s in (1, -1):
        m = (tf >= 0) & (side == s)
        if not m.any():
            continue
        r = bracket_outcome(book, tf[m], ref[m], H * 1000, d, k, s)
        ix = np.clip(r["i_exit"], 0, len(book.t) - 1)
        o = r["outcome"].copy()
        stale = (o == OUT_TIME) & (tf[m] + H * 1000 - book.t[ix] > STALE_MS)
        o[stale] = -1
        out[m], g[m], tx[m] = o, r["gross_bps"], book.t[ix]
    return out, g, tx


def sequential(te, tf, order_end, out, tx):
    """One position (or working order) at a time per symbol, signals in time order."""
    busy, take = -1, []
    for i in range(len(te)):
        if te[i] < busy:
            continue
        if tf[i] < 0:
            busy = order_end[i]
            continue
        if out[i] < 0:
            continue
        take.append(i)
        busy = tx[i]
    return np.array(take, int)


def summarise(ix, n_sig, out, g, side, ret, fee_rt, blocks):
    n = len(ix)
    if n == 0:
        return {"n": 0, "n_signals": n_sig}
    o, gg = out[ix], g[ix]
    net = gg - fee_rt
    mv = ret[ix] != 0
    dfm = pd.DataFrame({"b": blocks[ix], "net": net}).groupby("b").net.sum()
    ntp, nsl = int((o == OUT_TP).sum()), int((o == OUT_SL).sum())
    return {"n": n, "n_signals": n_sig, "tp_rate": ntp / n, "sl_rate": nsl / n, "time_rate": float((o == OUT_TIME).mean()),
            "tp_share_of_tpsl": ntp / (ntp + nsl) if ntp + nsl else np.nan,
            "dir_hit": float((np.sign(ret[ix][mv]) == side[ix][mv]).mean()) if mv.any() else np.nan,
            "gross": float(gg.mean()), "gross_se": float(gg.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan,
            "net": float(net.mean()), "net_sum": float(net.sum()), "months_net_pos": int((dfm > 0).sum()), "months": len(dfm)}


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    rng = np.random.default_rng(7)
    preds = {H: pl.read_parquet(IN / f"preds_H{H}.parquet").to_pandas() for H in HORIZONS}
    blk = pd.read_csv(IN / "blocks.csv")
    t_all = np.concatenate([p.t.to_numpy() for p in preds.values()])
    days = pd.date_range(pd.to_datetime(t_all.min(), unit="ms").normalize() - pd.Timedelta(days=1),
                         pd.to_datetime(t_all.max(), unit="ms").normalize() + pd.Timedelta(days=1)).strftime("%Y-%m-%d").tolist()
    modes = [("taker", 0), ("maker_ideal", 0)] + [(m, w) for m in ("maker_touch", "maker_thru") for w in WAITS_S]
    for sym in SYMS:
        mk = load_market(sym, days)
        book = BracketBook(mk[0], mk[1], mk[2])
        log(f"{sym}: {len(mk[0]):,} snapshots, {len(mk[3]):,} trades")
        for H in HORIZONS:
            P = preds[H][preds[H].sym == sym]
            b = blk[(blk.sym == sym) & (blk.H == H)]
            auc = float(np.average(b.dir_auc, weights=b.n_test))
            for q in QS:
                S = P[np.abs(P.pred) >= P[f"thr_{q}"]].sort_values("te")
                te = S.te.to_numpy().astype(np.int64)
                ret = S.ret.to_numpy()
                blocks = S.block.to_numpy()
                sides = {"model": np.sign(S.pred.to_numpy()), "random": rng.choice([-1.0, 1.0], len(te))}
                for mode, wait in modes:
                    fee_rt = 2 * TAKER if mode == "taker" else MAKER + TAKER
                    ent = {k: entries(te, s, mk, mode, wait) for k, s in sides.items()}
                    for d in TARGETS:
                        for k in STOPS:
                            res = {}
                            for nm, s in sides.items():
                                tf, ref, oend = ent[nm]
                                out, g, tx = brackets(book, tf, ref, s, H, d, k)
                                ix = sequential(te, tf, oend, out, tx)
                                res[nm] = summarise(ix, len(te), out, g, s, ret, fee_rt, blocks)
                            a, c = res["model"], res["random"]
                            rec = {"sym": sym, "H": H, "q": q, "entry": mode, "wait_s": wait, "target_bps": d, "stop_mult": k,
                                   "fee_rt": fee_rt, "wf_dir_auc_all_rows": auc, **a,
                                   "rand_n": c["n"], "rand_gross": c.get("gross", np.nan), "rand_net": c.get("net", np.nan),
                                   "rand_dir_hit": c.get("dir_hit", np.nan), "rand_tp_share": c.get("tp_share_of_tpsl", np.nan),
                                   "edge_vs_random": a.get("gross", np.nan) - c.get("gross", np.nan)}
                            fills = ent["model"][0] >= 0
                            rec["fill_rate_all_signals"] = float(fills.mean()) if len(fills) else np.nan
                            rows.append(rec)
                            if k == 1.0 and d in (10, 20):
                                log(f"{sym} H={H:>4} {q:>6} {mode:<11} w{wait:>2} d={d:>2} k={k}: n={a['n']:>5} fill "
                                    f"{rec['fill_rate_all_signals']:.0%} hit {a.get('dir_hit', np.nan):.3f} TP/(TP+SL) "
                                    f"{a.get('tp_share_of_tpsl', np.nan):.3f} gross {a.get('gross', np.nan):+.2f}"
                                    f"±{a.get('gross_se', np.nan):.2f} (rand {rec['rand_gross']:+.2f}) net {a.get('net', np.nan):+.2f}")
                pd.DataFrame(rows).to_csv(OUT / "results.csv", index=False)
        del mk, book


if __name__ == "__main__":
    run()
    log(f"done -> {OUT}")
