"""3-class bracket-label dataset (BTC / ETH / SOL / xyz:SP500), 30 s decision grid, look-back 1200 s, H 900 / 1200 s.

Label (symmetric bracket, stop = 1 x target, measured on the MID of the cleaned top-of-book):
  reference = mid of the first raw snapshot after both t and t + 500 ms (entry_book "next": no stale-book leak)
  +1  mid reaches ref (1 + d) before it reaches ref (1 - d) inside (t_e, t_e + H]   (long target first / short stopped)
  -1  mid reaches ref (1 - d) first                                               (short target first / long stopped)
   0  neither by t_e + H (time exit)
  With stop = target the long and the short bracket are mirror images, so one 3-class label covers both directions.
  Mid instead of bid/ask: makes the label exactly symmetric; spreads are 0.1-0.5 bps vs targets of 5-25 bps.
  Invalid (NaN): no fresh entry snapshot within 30 s, or a book gap > 30 s / data end inside the window.
Targets: BTC 15, 20 | ETH 20 | SOL 20, 25 | SP500 5 bps.
Rows: dataset period, fresh book at t (valid_now), >= 1200 s continuous history, label valid for both H.
Also stored: time of the first barrier hit (t_hit_*), mid return at the time exit (r_end_h*_bps), spread.

Usage: .venv/Scripts/python -u -m experiments.tri_label_dataset [BTC ETH SOL SP500]
Output: results/tri_label/dataset_<SYM>.parquet (features float32 + labels), labels_summary.csv
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd
import polars as pl

from hftlab import config as C
from hftlab import dataset as D
from hftlab import market as M
from hftlab.labels import RangeMin, first_hit, forward_min_ask
from experiments.prep_tri import cfg as ds_cfg

OUT = C.ROOT / "results" / "tri_label"
OUT.mkdir(parents=True, exist_ok=True)
HS = (900, 1200)
LOOKBACK = 1200
LAT_MS, STALE_MS, GAP_MS = 500, 30_000, 30_000
TARGETS = {"BTC": (15, 20), "ETH": (20,), "SOL": (20, 25), "SP500": (5,)}
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def tri_outcome(bt, mid, lv_max, lv_min, t_e, ref, h_ms, d_bps):
    j0 = np.searchsorted(bt, t_e, side="right")
    j1 = np.searchsorted(bt, t_e + h_ms, side="right") - 1
    up = np.round(ref * (1 + d_bps / 1e4), 9)
    dn = np.round(ref * (1 - d_bps / 1e4), 9)
    iu = first_hit(lv_max, j0, j1, up, lambda v, th: v >= th)
    idn = first_hit(lv_min, j0, j1, dn, lambda v, th: v <= th)
    y = np.zeros(len(t_e), np.int8)
    upf = (iu >= 0) & ((idn < 0) | (iu < idn))
    dnf = (idn >= 0) & ~upf
    y[upf], y[dnf] = 1, -1
    ih = np.where(upf, iu, np.where(dnf, idn, -1))
    t_hit = np.where(ih >= 0, bt[np.clip(ih, 0, len(bt) - 1)], -1)
    r_end = (mid[np.clip(j1, 0, len(mid) - 1)] / ref - 1) * 1e4
    return y, t_hit, r_end


def build(sym):
    cfg = ds_cfg(sym)
    man = D.prepare(cfg, log=lambda *_: None)
    fdir = C.PREP_DIR / "features" / man["keys"]["features"]
    ldir = C.PREP_DIR / "labels" / man["keys"]["labels"]
    cols = [c for c, w in man["feature_windows"].items() if w <= LOOKBACK]
    s_ms, e_ms = man["period"]["start_ms"], man["period"]["end_ms"]
    avail = set(M.raw_days(inst=cfg.instrument))
    frames, stats = [], {"rows_grid": 0, "stale_or_history": 0, "fwd_invalid": 0, "no_entry": 0}
    for i, d in enumerate(man["days"]):
        fe = pl.read_parquet(fdir / f"{d}.parquet", columns=["t", "bid", "ask", "since_gap_s", "valid_now"] + cols)
        lab = pl.read_parquet(ldir / f"{d}.parquet", columns=["t"] + [f"fwd_valid_{H}" for H in HS])
        assert (fe["t"] == lab["t"]).all()
        t = fe["t"].to_numpy()
        keep = (t >= s_ms) & (t < e_ms) & (t + max(HS) * 1000 <= e_ms)
        stats["rows_grid"] += int(keep.sum())
        k2 = keep & fe["valid_now"].to_numpy() & (fe["since_gap_s"].to_numpy() >= LOOKBACK)
        stats["stale_or_history"] += int((keep & ~k2).sum())
        k3 = k2.copy()
        for H in HS:
            k3 &= lab[f"fwd_valid_{H}"].to_numpy()
        stats["fwd_invalid"] += int((k2 & ~k3).sum())
        if not k3.any():
            continue
        # top of book of this day + next day (windows reach <= 1200 s + entry delay into the next day)
        days = [d, (pd.Timestamp(d) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")]
        b = pl.concat([D._top_of_book(cfg, x) for x in days if x in avail]).unique("t", keep="last", maintain_order=True).sort("t")
        bt = b["t"].to_numpy()
        mid = (b["bid"].to_numpy() + b["ask"].to_numpy()) / 2
        tr = t[k3]
        tt = tr + LAT_MS
        k = np.maximum(np.searchsorted(bt, tt, side="left"), np.searchsorted(bt, tr, side="right"))
        kc = np.clip(k, 0, len(bt) - 1)
        ok = (k < len(bt)) & (bt[kc] - tt <= STALE_MS)
        t_e, ref = bt[kc], mid[kc]
        for H in HS:     # window validity measured from the entry snapshot
            ok &= forward_min_ask(bt, mid, t_e, H * 1000, GAP_MS)["valid"]
        stats["no_entry"] += int((~ok).sum())
        rows = np.flatnonzero(k3)[ok]
        t_e, ref = t_e[ok], ref[ok]
        lv_max, lv_min = RangeMin(mid, np.maximum).levels, RangeMin(mid, np.minimum).levels
        out = {"t": t[rows], "t_entry": t_e, "mid_entry": ref,
               "spread_bps": ((fe["ask"].to_numpy() - fe["bid"].to_numpy()) / ((fe["ask"].to_numpy() + fe["bid"].to_numpy()) / 2) * 1e4)[rows]}
        for H in HS:
            for dd in TARGETS[sym]:
                y, th, r_end = tri_outcome(bt, mid, lv_max, lv_min, t_e, ref, H * 1000, dd)
                out[f"y_d{dd}_h{H}"] = y
                out[f"t_hit_d{dd}_h{H}"] = th
            out[f"r_end_h{H}_bps"] = r_end
        f = pl.DataFrame(out).with_columns(pl.lit(sym).alias("sym"))
        X = fe.select(cols)[rows].with_columns(pl.all().cast(pl.Float32))
        frames.append(pl.concat([f, X], how="horizontal"))
        if (i + 1) % 60 == 0:
            log(f"{sym}: {i + 1}/{len(man['days'])} days")
    df = pl.concat(frames)
    p = OUT / f"dataset_{sym}.parquet"
    df.write_parquet(p)
    log(f"{sym}: {df.height:,} rows x {len(cols)} features -> {p} ({p.stat().st_size / 1e9:.2f} GB); "
        f"dropped {stats}")
    summ = []
    for H in HS:
        for dd in TARGETS[sym]:
            y = df[f"y_d{dd}_h{H}"].to_numpy()
            summ.append({"sym": sym, "H": H, "d": dd, "rows": len(y), "p_up": (y == 1).mean(), "p_time": (y == 0).mean(),
                         "p_down": (y == -1).mean()})
            log(f"{sym} d={dd} H={H}: +1 {summ[-1]['p_up']:.3f}  0 {summ[-1]['p_time']:.3f}  -1 {summ[-1]['p_down']:.3f}")
    return summ, stats


if __name__ == "__main__":
    rows = []
    for s in sys.argv[1:] or list(TARGETS):
        summ, st = build(s)
        rows += [r | st for r in summ]
    p = OUT / "labels_summary.csv"
    old = pd.read_csv(p) if p.exists() else pd.DataFrame()
    new = pd.DataFrame(rows)
    if len(old):
        old = old[~old.sym.isin(new.sym.unique())]
    pd.concat([old, new]).to_csv(p, index=False)
