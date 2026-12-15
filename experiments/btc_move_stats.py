"""Typical BTC price move over 5- and 10-minute windows (Hyperliquid trades)."""
import glob, numpy as np, pandas as pd
files = sorted(glob.glob("data/cryptohftdata/hl/BTC/trades/*.parquet"))
bars = []
for f in files:
    d = pd.read_parquet(f, columns=["trade_time", "price"])
    if d.empty: continue
    d["price"] = d["price"].astype(float)
    d.index = pd.to_datetime(d["trade_time"], unit="ms")
    m = d["price"].resample("1min").agg(["first", "max", "min", "last"])
    bars.append(m)
m = pd.concat(bars).sort_index()
m = m[~m.index.duplicated()]
m["last"] = m["last"].ffill()
print(f"days={len(files)} span={m.index[0]}..{m.index[-1]} price range {m['last'].min():.0f}-{m['last'].max():.0f}")
rows = []
for w in (5, 10):
    g = m.resample(f"{w}min").agg({"first": "first", "max": "max", "min": "min", "last": "last"}).dropna()
    prev = g["last"].shift(1)
    ret = (np.log(g["last"] / prev) * 1e4).dropna()
    rng = ((g["max"] - g["min"]) / g["min"] * 1e4)
    absusd = (g["last"] - prev).abs().dropna()
    for name, s in [("abs close-close bps", ret.abs()), ("high-low range bps", rng), ("abs close-close $", absusd)]:
        q = s.quantile([.25, .5, .75, .9, .95, .99])
        rows.append({"window": f"{w}m", "metric": name, "mean": s.mean(), "p25": q[.25], "median": q[.5],
                     "p75": q[.75], "p90": q[.9], "p95": q[.95], "p99": q[.99], "n": len(s)})
    rows.append({"window": f"{w}m", "metric": "std of return bps", "mean": ret.std(), "n": len(ret)})
    for thr in (4.5, 9, 10, 15, 20, 25):
        rows.append({"window": f"{w}m", "metric": f"P(|ret|>{thr} bps)", "mean": (ret.abs() > thr).mean(), "n": len(ret)})
        rows.append({"window": f"{w}m", "metric": f"P(range>{thr} bps)", "mean": (rng > thr).mean(), "n": len(rng)})
    # monthly median abs move to show regime drift
    mo = ret.abs().groupby(ret.index.to_period("M")).median()
    print(f"\n{w}m median |ret| bps by month:\n", mo.round(1).to_string())
    hr = ret.abs().groupby(ret.index.hour).median()
    print(f"{w}m median |ret| bps by UTC hour:\n", hr.round(1).to_string())
out = pd.DataFrame(rows)
out.to_csv("results/tmp/btc_move_stats.csv", index=False)
pd.set_option("display.width", 200)
print(out.round(2).to_string(index=False))
