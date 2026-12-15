"""Bracket outcome mix vs target distance and horizon at a 60 s decision grid (no model: every row traded).
Usage: uv run python -m experiments.target_scan_bracket [dataset_id]"""
import sys

import numpy as np
import polars as pl

from hftlab import config as C
from hftlab import dataset as D

ds = sys.argv[1] if len(sys.argv) > 1 else "ds_4dc35b6e0321"
man = D.load_manifest(ds)
k = man["keys"]
fe = pl.concat([pl.read_parquet(C.PREP_DIR / "features" / k["features"] / f"{d}.parquet",
                                columns=["t", "bid", "ask", "valid_now", "spread_bps"]) for d in man["days"]])
fe = fe.filter((pl.col("t") % 60_000 == 0) & pl.col("valid_now"))
t, bid, ask = fe["t"].to_numpy(), fe["bid"].to_numpy(), fe["ask"].to_numpy()
print(f"{len(t):,} decisions at 60 s; median spread {np.nanmedian(fe['spread_bps'].to_numpy()):.2f} bps; fee 0.9 bps/side")
print(" H    d | tp%    sl%    timeout% | P(tp | tp or sl) | break-even P | mean net bps/trade if every row traded (short)")
fee = 1.8
for H in (60, 120, 300, 600):
    for d in (3, 5, 8, 10, 15, 20):
        lab = pl.concat([pl.read_parquet(C.PREP_DIR / "labels" / k["labels"] / f"{dd}.parquet", columns=["t", f"fwd_valid_{H}"])
                         for dd in man["days"]]).filter(pl.col("t") % 60_000 == 0) if d == 3 else lab
        v = np.isin(t, lab.filter(pl.col(f"fwd_valid_{H}"))["t"].to_numpy())
        br = D.bracket_labels(man, t, bid, ask, v, d, H, 1.0)
        o, g = br["out_fall"][v], br["gross_fall_bps"][v]
        tp, sl = (o == 0).mean(), (o == 1).mean()
        print(f"{H:3d} {d:4d} | {tp:6.2%} {sl:6.2%} {(o == 2).mean():7.2%}  | {tp / (tp + sl):14.1%}   | "
              f"{(d + fee) / (2 * d):10.1%}   | {np.nanmean(g) - fee:+.2f}")
