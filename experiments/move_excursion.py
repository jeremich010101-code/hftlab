"""Max adverse/favourable excursion over H seconds from every 5 s decision point (hftlab cleaned book).

fall = open - low, rise = high - open, in bps of the open:
  mid : (mid_t - min mid) / mid_t,         (max mid - mid_t) / mid_t
  exec: (bid_t - min ask) / bid_t,          (max bid - ask_t) / ask_t     (= hftlab touch label, spread included)
Window = (t, t+H]; windows containing a book gap > 30 s or a stale open (> 30 s) are dropped.
Usage: python experiments/move_excursion.py SOL [BTC ...]
"""
import glob
import sys

import numpy as np
import pandas as pd
import polars as pl

import os
STEP_MS, GAP_MS = 5000, 30_000
HS = tuple(int(x) for x in os.environ.get("HS", "300,600").split(","))   # horizons (s), e.g. HS=900,1200
SUB_S = int(os.environ.get("SUB_S", "0"))   # >0: keep only decision points every SUB_S seconds (e.g. SUB_S=60)
THR = (5, 10, 15, 20, 25, 30, 40, 50)


def load(sym):
    from hftlab import market as M
    for d in M.raw_days(inst=sym):
        M.ensure_clean_day(d, log=lambda *_: None, inst=sym)
    parts = []
    for f in sorted(glob.glob(str(M.market_dir(sym) / "book_*.parquet"))):
        b = pl.read_parquet(f, columns=["t_rx", "bp0", "ap0", "bad", "crossed"])
        parts.append(b.filter(~(b["bad"] | b["crossed"])).select("t_rx", "bp0", "ap0"))
    b = pl.concat(parts).sort("t_rx").unique("t_rx", keep="last", maintain_order=True)
    return b["t_rx"].to_numpy() // 1_000_000 if b["t_rx"].dtype == pl.Int64 and b["t_rx"].max() > 1e14 else b["t_rx"].to_numpy(), \
        b["bp0"].to_numpy(), b["ap0"].to_numpy()


def fwd_ext(x, w, fn):
    """fn over x[k+1 .. k+w] (bins after k)."""
    s = pd.Series(x[::-1])
    r = getattr(s.rolling(w, min_periods=1), fn)().to_numpy()[::-1]
    return np.concatenate([r[1:], [np.nan]])


def run(sym):
    t, bid, ask = load(sym)
    mid = (bid + ask) / 2
    k = (t - t[0]) // STEP_MS
    nb = int(k[-1]) + 1
    df = pd.DataFrame({"k": k, "bid": bid, "ask": ask, "mid": mid, "gap": np.diff(t, prepend=t[0])})
    g = df.groupby("k").agg(bmax=("bid", "max"), amin=("ask", "min"), mmax=("mid", "max"), mmin=("mid", "min"),
                            b_last=("bid", "last"), a_last=("ask", "last"), m_last=("mid", "last"), gap=("gap", "max"))
    g = g.reindex(range(nb))
    has = g["b_last"].notna().to_numpy()
    last_k = pd.Series(np.where(has, np.arange(nb), np.nan)).ffill().to_numpy()
    o = g[["b_last", "a_last", "m_last"]].ffill().to_numpy()
    t_dec = t[0] + (np.arange(nb) + 1) * STEP_MS                     # decision at the end of bin k
    stale = (np.arange(nb) - last_k) * STEP_MS > GAP_MS
    stale |= np.isnan(last_k)
    # gap inside window: a snapshot gap > GAP_MS ending in a later bin, or empty-bin run > GAP_MS at the end
    gapbin = np.nan_to_num(g["gap"].to_numpy(), nan=0.0)
    empty_run = pd.Series(~has).groupby((has).cumsum()).cumsum().to_numpy() * STEP_MS
    out = []
    ts = pd.to_datetime(t_dec, unit="ms", utc=True)
    for H in HS:
        w = H * 1000 // STEP_MS
        gmax = fwd_ext(np.maximum(gapbin, empty_run), w, "max")
        valid = ~stale & (gmax <= GAP_MS)
        valid[-w:] = False
        if SUB_S:
            valid &= (t_dec // STEP_MS) % (SUB_S * 1000 // STEP_MS) == 0
        res = {"mid fall": (o[:, 2] - fwd_ext(g["mmin"].to_numpy(), w, "min")) / o[:, 2],
               "mid rise": (fwd_ext(g["mmax"].to_numpy(), w, "max") - o[:, 2]) / o[:, 2],
               "exec fall": (o[:, 0] - fwd_ext(g["amin"].to_numpy(), w, "min")) / o[:, 0],
               "exec rise": (fwd_ext(g["bmax"].to_numpy(), w, "max") - o[:, 1]) / o[:, 1]}
        spread = ((o[:, 1] - o[:, 0]) / o[:, 2] * 1e4)[valid]
        for name, v in res.items():
            v = v[valid] * 1e4
            r = {"sym": sym, "H_s": H, "measure": name, "n": len(v), "mean": v.mean(), "p10": np.percentile(v, 10),
                 "p25": np.percentile(v, 25), "median": np.median(v), "p75": np.percentile(v, 75),
                 "p90": np.percentile(v, 90), "p99": np.percentile(v, 99)}
            for d in THR:
                r[f">={d}"] = (v >= d).mean()
            out.append(r)
        # session split (median exec fall / rise)
        ny = ts[valid].tz_convert("America/New_York")
        mins = ny.hour * 60 + ny.minute
        sess = np.where(ny.dayofweek >= 5, "weekend", np.where((mins >= 570) & (mins < 960), "US cash", "off-hours"))
        for name in ("exec fall", "exec rise"):
            v = res[name][valid] * 1e4
            for s in ("US cash", "off-hours", "weekend"):
                out.append({"sym": sym, "H_s": H, "measure": f"{name} [{s}]", "n": int((sess == s).sum()),
                            "median": np.median(v[sess == s]), "p90": np.percentile(v[sess == s], 90),
                            **{f">={d}": (v[sess == s] >= d).mean() for d in THR}})
        out.append({"sym": sym, "H_s": H, "measure": "spread", "n": len(spread), "mean": spread.mean(),
                    "median": np.median(spread), "p90": np.percentile(spread, 90)})
        print(f"{sym} H={H}: {valid.sum():,} valid windows of {nb:,}; period {ts[0]:%Y-%m-%d}..{ts[-1]:%Y-%m-%d}", flush=True)
    return out


if __name__ == "__main__":
    rows = [r for s in (sys.argv[1:] or ["SOL"]) for r in run(s)]
    out = pd.DataFrame(rows)
    out.to_csv("results/tmp/move_excursion_" + "_".join(x.replace(":", "-") for x in (sys.argv[1:] or ["SOL"])) + "_H" + "-".join(map(str, HS)) + (f"_sub{SUB_S}" if SUB_S else "") + ".csv", index=False)
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 30)
    pct = [c for c in out.columns if c.startswith(">=")]
    show = out.copy()
    show[pct] = (show[pct] * 100).round(1)
    print(show.round(2).to_string(index=False))
