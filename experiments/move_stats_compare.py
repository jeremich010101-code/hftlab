"""Typical price move over N-minute windows: BTC vs xyz:SP500 (Hyperliquid trades), common period."""
import glob, numpy as np, pandas as pd
SRC = {"BTC": "data/cryptohftdata/hl/BTC/trades", "SP500": "data/cryptohftdata/daily/trades"}
START, END = "2026-04-14", "2026-11-02"   # SP500 clean from 04-14; common end
WINDOWS = (5, 10, 15, 20)

def minute_bars(path):
    out = []
    for f in sorted(glob.glob(f"{path}/*.parquet")):
        day = f[-18:-8]
        if not (START <= day <= END): continue
        d = pd.read_parquet(f, columns=["trade_time", "price"])
        if d.empty: continue
        d.index = pd.to_datetime(d["trade_time"], unit="ms")
        out.append(d["price"].astype(float).resample("1min").agg(["max", "min", "last"]))
    m = pd.concat(out).sort_index()
    m = m[~m.index.duplicated()]
    m = m[START:END + " 23:59"]
    return m.reindex(pd.date_range(m.index[0], m.index[-1], freq="1min"))

def session(idx):
    # US cash session 09:30-16:00 New York, Mon-Fri
    ny = idx.tz_localize("UTC").tz_convert("America/New_York")
    mins = ny.hour * 60 + ny.minute
    wk = ny.dayofweek < 5
    s = np.where(~wk, "weekend", np.where((mins >= 570) & (mins < 960), "US cash", "weekday off-hours"))
    return pd.Series(s, index=idx)

rows, sess_rows = [], []
for sym, path in SRC.items():
    m = minute_bars(path)
    m["last"] = m["last"].ffill()
    for w in WINDOWS:
        g = m.resample(f"{w}min").agg({"max": "max", "min": "min", "last": "last"})
        ret = (np.log(g["last"] / g["last"].shift(1)) * 1e4).dropna()
        rng = ((g["max"] - g["min"]) / g["min"] * 1e4).dropna()  # windows with >=1 trade
        a = ret.abs()
        r = {"sym": sym, "window": w, "n": len(ret), "median|ret|": a.median(), "mean|ret|": a.mean(),
             "std": ret.std(), "p75|ret|": a.quantile(.75), "p90|ret|": a.quantile(.9),
             "p99|ret|": a.quantile(.99), "median range": rng.median(), "p90 range": rng.quantile(.9)}
        for t in (1.8, 9, 10, 15, 20, 25):
            r[f"P|ret|>{t}"] = (a > t).mean()
        rows.append(r)
        s = session(ret.index)
        for k, v in a.groupby(s):
            sess_rows.append({"sym": sym, "window": w, "session": k, "median|ret|": v.median(),
                              "std": ret[s == k].std(), "n": len(v)})
out = pd.DataFrame(rows); so = pd.DataFrame(sess_rows)
out.to_csv("results/tmp/move_stats_compare.csv", index=False)
so.to_csv("results/tmp/move_stats_compare_session.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(out.round(3).to_string(index=False))
print()
print(so.pivot_table(index=["sym", "window"], columns="session", values="median|ret|").round(2))
print(so.pivot_table(index=["sym", "window"], columns="session", values="std").round(2))
