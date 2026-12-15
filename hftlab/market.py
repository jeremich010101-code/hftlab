"""Raw -> cleaned market data (immutable raw, cached cleaned tables) and data-quality validation.

Raw layout (cryptohftdata Hyperliquid export, one parquet per UTC day):
  orderbook/<day>.parquet   FULL 20-level snapshots (event_type == 'snapshot' only; 2 sides x 20 rows
                            per snapshot). There are no incremental diffs, so there is nothing to
                            replay and no sequence continuity to check beyond snapshot gaps.
                            received_time = collector clock (ns), event_time = exchange clock (ms).
                            price / quantity are strings.
  trades/<day>.parquet      every trade; trade_time (exchange ms), received_time (ns);
                            is_buyer_maker True => seller was the aggressor.
  mark_price/<day>.parquet  mark, oracle index, funding rate, ~5 s (until mid-June) / ~15 s cadence;
                            event_time unit mixes ns/ms, so received_time is used for both clocks.
  open_interest/<day>.parquet  sum_open_interest (contracts), same cadence/clock as mark_price; files
                            are not guaranteed sorted -> sorted by received_time here.

Instruments: xyz:SP500 reads C.RAW_DIR (data/cryptohftdata/daily); others read data/cryptohftdata/hl/<SYM>
(same layout; see config.INSTRUMENTS). Every function takes `inst` (default xyz:SP500).

Cleaned per-day tables (lab/prepared/market/<MARKET_VERSION>[_<SYM>]/):
  book_<day>.parquet   one row per unique snapshot: t_rx, t_ex (ms), bp0..bp19, bq0..bq19,
                       ap0..ap19, aq0..aq19, n_bid, n_ask, flags (crossed, locked, bad).
  trades_<day>.parquet t_rx, t_ex, price, qty, sign(+1 buy aggressor / -1 sell aggressor)
  mark_<day>.parquet   t_rx, mark, index, funding
  oi_<day>.parquet     t_rx, oi
  quality_<day>.json   per-day validation counts
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from . import config as C

LEVELS = 20
MIN_FILE_BYTES = 2000  # the export writes ~600-byte empty files for days without data


# ------------------------------------------------------------------ raw inventory
def _raw(raw_dir, inst) -> Path:
    return Path(raw_dir) if raw_dir else C.raw_dir_for(inst)


def raw_days(kind: str = "orderbook", raw_dir: Path | None = None, inst: str = C.DEFAULT_INSTRUMENT) -> list[str]:
    d = _raw(raw_dir, inst) / kind
    if not d.exists():
        return []
    return sorted(p.stem for p in d.glob("*.parquet") if p.stat().st_size > MIN_FILE_BYTES)


def raw_identity(day: str, raw_dir: Path | None = None, inst: str = C.DEFAULT_INSTRUMENT) -> dict:
    """Cheap identity of the raw inputs for a day (name, size, mtime) used in cache keys."""
    out = {}
    for kind in ("orderbook", "trades", "mark_price", "open_interest"):
        p = _raw(raw_dir, inst) / kind / f"{day}.parquet"
        out[kind] = [p.stat().st_size, int(p.stat().st_mtime)] if p.exists() else None
    return out


def available_range(raw_dir: Path | None = None, inst: str = C.DEFAULT_INSTRUMENT) -> dict:
    """Available data range from file names, refined by actual first/last snapshot timestamps."""
    days = raw_days("orderbook", raw_dir, inst)
    if not days:
        return {"days": [], "first": None, "last": None, "n_days": 0, "instrument": inst}
    base = _raw(raw_dir, inst) / "orderbook"
    first = pl.read_parquet(base / f"{days[0]}.parquet", columns=["received_time"])["received_time"].min()
    last = pl.read_parquet(base / f"{days[-1]}.parquet", columns=["received_time"])["received_time"].max()
    import pandas as pd
    all_days = pd.date_range(days[0], days[-1], freq="D").strftime("%Y-%m-%d")
    return {"days": days, "n_days": len(days), "instrument": inst,
            "first": pd.Timestamp(first, unit="ns", tz="UTC").isoformat(),
            "last": pd.Timestamp(last, unit="ns", tz="UTC").isoformat(),
            "missing_days": sorted(set(all_days) - set(days))}


# ------------------------------------------------------------------ cleaning
@dataclass
class CleanResult:
    book: pl.DataFrame
    quality: dict


def clean_book(raw: pl.DataFrame, levels: int = LEVELS) -> CleanResult:
    """Reconstruct one row per snapshot from long-format snapshot rows, and validate.

    Rules:
      * duplicate snapshots (same event_time received more than once): keep the earliest receipt.
      * duplicate (side, price) rows inside one snapshot: keep the first.
      * a snapshot is `bad` if any price <= 0, quantity <= 0, non-finite values, a side is empty,
        or level prices are not strictly monotone (bids descending, asks ascending).
      * crossed (bid0 > ask0) and locked (bid0 == ask0) are flagged separately.
    """
    q: dict = {"raw_rows": raw.height}
    if raw.height == 0:
        return CleanResult(pl.DataFrame(), {**q, "snapshots": 0})
    et = raw["event_type"].unique().to_list() if "event_type" in raw.columns else ["snapshot"]
    q["event_types"] = sorted(map(str, et))
    raw = raw.filter(pl.col("event_type") == "snapshot") if "event_type" in raw.columns else raw
    x = raw.select(
        pl.col("received_time").cast(pl.Int64),
        pl.col("event_time").cast(pl.Int64),
        pl.col("side"),
        pl.col("price").cast(pl.Float64, strict=False).alias("price"),
        pl.col("quantity").cast(pl.Float64, strict=False).alias("qty"),
    )
    q["unparseable_values"] = int(x.select(pl.col("price").is_null().sum() + pl.col("qty").is_null().sum()).item())
    first_rx = x.group_by("event_time").agg(pl.col("received_time").min().alias("rx0"),
                                            pl.col("received_time").n_unique().alias("n_rx"))
    q["duplicate_snapshots"] = int((first_rx["n_rx"] - 1).sum())
    x = x.join(first_rx.select("event_time", "rx0"), on="event_time").filter(pl.col("received_time") == pl.col("rx0"))
    n0 = x.height
    x = x.unique(["event_time", "side", "price"], keep="first", maintain_order=True)
    q["duplicate_levels"] = n0 - x.height
    q["nonpositive_price_rows"] = int((x["price"] <= 0).sum())
    q["nonpositive_qty_rows"] = int((x["qty"] <= 0).sum())
    q["unknown_side_rows"] = int((~x["side"].is_in(["bid", "ask"])).sum())

    snaps = first_rx.select("event_time", pl.col("rx0").alias("received_time")).sort("event_time")
    parts = [snaps]
    for side, desc, k in (("bid", True, "b"), ("ask", False, "a")):
        s = (x.filter(pl.col("side") == side).sort(["event_time", "price"], descending=[False, desc])
             .with_columns(pl.int_range(pl.len()).over("event_time").alias("lvl")))
        cnt = s.group_by("event_time").agg(pl.len().alias(f"n_{side}"),
                                           ((pl.col("price") <= 0) | (pl.col("qty") <= 0) |
                                            pl.col("price").is_null() | pl.col("qty").is_null()).sum().alias(f"bad_{side}"))
        s = s.filter(pl.col("lvl") < levels)
        wide = s.pivot(on="lvl", index="event_time", values=["price", "qty"], aggregate_function="first")
        ren = {}
        for c in wide.columns:
            if c == "event_time":
                continue
            v, lvl = c.rsplit("_", 1)
            ren[c] = f"{k}{'p' if v == 'price' else 'q'}{lvl}"
        wide = wide.rename(ren)
        for i in range(levels):
            for v in "pq":
                if f"{k}{v}{i}" not in wide.columns:
                    wide = wide.with_columns(pl.lit(None, dtype=pl.Float64).alias(f"{k}{v}{i}"))
        parts.append(wide.join(cnt, on="event_time", how="left"))
    book = parts[0].join(parts[1], on="event_time", how="left").join(parts[2], on="event_time", how="left")
    order = ["received_time", "event_time"] + [f"{k}{v}{i}" for k in "ba" for v in "pq" for i in range(levels)] + \
        ["n_bid", "n_ask", "bad_bid", "bad_ask"]
    book = book.select(order).with_columns(pl.col("n_bid", "n_ask", "bad_bid", "bad_ask").fill_null(0))

    bp = book.select([f"bp{i}" for i in range(levels)]).to_numpy()
    ap = book.select([f"ap{i}" for i in range(levels)]).to_numpy()
    with np.errstate(invalid="ignore"):
        mono_b = np.all(np.nan_to_num(np.diff(bp, axis=1), nan=-1) < 0, axis=1)
        mono_a = np.all(np.nan_to_num(np.diff(ap, axis=1), nan=1) > 0, axis=1)
    empty = (book["n_bid"].to_numpy() == 0) | (book["n_ask"].to_numpy() == 0)
    bad = empty | (book["bad_bid"].to_numpy() > 0) | (book["bad_ask"].to_numpy() > 0) | ~mono_b | ~mono_a
    b0, a0 = bp[:, 0], ap[:, 0]
    with np.errstate(invalid="ignore"):
        crossed = ~bad & (b0 > a0)
        locked = ~bad & (b0 == a0)
    book = book.with_columns(
        (pl.col("received_time") // 1_000_000).alias("t_rx"),
        pl.col("event_time").alias("t_ex"),
        pl.Series("bad", bad), pl.Series("crossed", crossed), pl.Series("locked", locked),
    ).drop(["received_time", "event_time", "bad_bid", "bad_ask"]).sort("t_rx", maintain_order=True)

    t_rx, t_ex = book["t_rx"].to_numpy(), book["t_ex"].to_numpy()
    q.update({
        "snapshots": book.height,
        "bad_snapshots": int(bad.sum()), "crossed_snapshots": int(crossed.sum()),
        "locked_snapshots": int(locked.sum()), "empty_side_snapshots": int(empty.sum()),
        "nonmonotone_snapshots": int((~mono_b | ~mono_a).sum()),
        "short_book_snapshots": int(((book["n_bid"].to_numpy() < levels) | (book["n_ask"].to_numpy() < levels)).sum()),
        "exchange_time_out_of_order_vs_receipt": int((np.diff(t_ex) < 0).sum()) if len(t_ex) > 1 else 0,
        "median_interval_s": float(np.median(np.diff(t_rx)) / 1000) if len(t_rx) > 1 else None,
        "max_interval_s": float(np.max(np.diff(t_rx)) / 1000) if len(t_rx) > 1 else None,
        "median_feed_lag_s": float(np.median(t_rx - t_ex) / 1000) if len(t_rx) else None,
        "first_t": int(t_rx.min()) if len(t_rx) else None, "last_t": int(t_rx.max()) if len(t_rx) else None,
    })
    return CleanResult(book, q)


def clean_trades(raw: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    q = {"raw_rows": raw.height}
    if raw.height == 0:
        return pl.DataFrame(schema={"t_rx": pl.Int64, "t_ex": pl.Int64, "price": pl.Float64, "qty": pl.Float64, "sign": pl.Int8}), q
    t = raw.select((pl.col("received_time").cast(pl.Int64) // 1_000_000).alias("t_rx"),
                   pl.col("trade_time").cast(pl.Int64).alias("t_ex"),
                   pl.col("price").cast(pl.Float64, strict=False), pl.col("quantity").cast(pl.Float64, strict=False).alias("qty"),
                   pl.when(pl.col("is_buyer_maker")).then(-1).otherwise(1).cast(pl.Int8).alias("sign"),
                   pl.col("trade_id"))
    n = t.height
    t = t.unique(["trade_id", "t_ex", "price", "qty", "sign"], keep="first", maintain_order=True)
    q["duplicate_trades"] = n - t.height
    bad = (t["price"] <= 0) | (t["qty"] <= 0) | t["price"].is_null() | t["qty"].is_null()
    q["invalid_trades"] = int(bad.sum())
    t = t.filter(~bad).drop("trade_id").sort("t_rx", maintain_order=True)
    q["rows"] = t.height
    return t, q


def clean_mark(raw: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    q = {"raw_rows": raw.height}
    if raw.height == 0:
        return pl.DataFrame(schema={"t_rx": pl.Int64, "mark": pl.Float64, "index": pl.Float64, "funding": pl.Float64}), q
    m = raw.select((pl.col("received_time").cast(pl.Int64) // 1_000_000).alias("t_rx"),
                   pl.col("mark_price").cast(pl.Float64, strict=False).alias("mark"),
                   pl.col("index_price").cast(pl.Float64, strict=False).alias("index"),
                   pl.col("funding_rate").cast(pl.Float64, strict=False).alias("funding")).sort("t_rx")
    bad = (m["mark"] <= 0) | (m["index"] <= 0) | m["mark"].is_null() | m["index"].is_null()
    q["invalid_rows"] = int(bad.sum())
    return m.filter(~bad), q


def clean_oi(raw: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    q = {"raw_rows": raw.height}
    if raw.height == 0:
        return pl.DataFrame(schema={"t_rx": pl.Int64, "oi": pl.Float64}), q
    o = raw.select((pl.col("received_time").cast(pl.Int64) // 1_000_000).alias("t_rx"),
                   pl.col("sum_open_interest").cast(pl.Float64, strict=False).alias("oi"))
    q["unsorted_input"] = not o["t_rx"].is_sorted()
    o = o.sort("t_rx")
    bad = (o["oi"] < 0) | o["oi"].is_null()
    q["invalid_rows"] = int(bad.sum())
    o = o.filter(~bad)
    n = o.height
    o = o.unique("t_rx", keep="last", maintain_order=True)
    q["duplicate_rows"] = n - o.height
    q["rows"] = o.height
    return o, q


# ------------------------------------------------------------------ cache
def market_dir(inst: str = C.DEFAULT_INSTRUMENT) -> Path:
    p = C.PREP_DIR / "market" / (C.MARKET_VERSION + C.inst_suffix(inst))
    p.mkdir(parents=True, exist_ok=True)
    return p


def _atomic_write_parquet(df: pl.DataFrame, path: Path):
    tmp = path.with_suffix(".tmp")
    df.write_parquet(tmp)
    os.replace(tmp, path)


def _atomic_write_json(obj, path: Path):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    os.replace(tmp, path)


def ensure_clean_day(day: str, log=print, inst: str = C.DEFAULT_INSTRUMENT) -> dict:
    """Clean one raw day if the cached copy is missing or stale. Returns {'quality', 'cached'}."""
    d = market_dir(inst)
    ident = raw_identity(day, inst=inst)
    meta_p = d / f"quality_{day}.json"
    if meta_p.exists():
        meta = json.loads(meta_p.read_text())
        if meta.get("identity") == ident and meta.get("version") == C.MARKET_VERSION and (d / f"book_{day}.parquet").exists():
            return {"quality": meta, "cached": True}
    raw = C.raw_dir_for(inst)
    rb = pl.read_parquet(raw / "orderbook" / f"{day}.parquet",
                         columns=["received_time", "event_time", "event_type", "side", "price", "quantity"])
    cb = clean_book(rb)
    del rb
    tp, mp = raw / "trades" / f"{day}.parquet", raw / "mark_price" / f"{day}.parquet"
    tr, tq = clean_trades(pl.read_parquet(tp, columns=["received_time", "trade_time", "trade_id", "price", "quantity",
                                                       "is_buyer_maker"])) if tp.exists() and tp.stat().st_size > MIN_FILE_BYTES else clean_trades(pl.DataFrame())
    mk, mq = clean_mark(pl.read_parquet(mp, columns=["received_time", "mark_price", "index_price", "funding_rate"])) \
        if mp.exists() and mp.stat().st_size > MIN_FILE_BYTES else clean_mark(pl.DataFrame())
    op = raw / "open_interest" / f"{day}.parquet"
    oi, oq = clean_oi(pl.read_parquet(op, columns=["received_time", "sum_open_interest"])) \
        if op.exists() and op.stat().st_size > MIN_FILE_BYTES else clean_oi(pl.DataFrame())
    _atomic_write_parquet(cb.book, d / f"book_{day}.parquet")
    _atomic_write_parquet(tr, d / f"trades_{day}.parquet")
    _atomic_write_parquet(mk, d / f"mark_{day}.parquet")
    _atomic_write_parquet(oi, d / f"oi_{day}.parquet")
    meta = {"day": day, "version": C.MARKET_VERSION, "identity": ident, "book": cb.quality, "trades": tq, "mark": mq, "oi": oq}
    _atomic_write_json(meta, meta_p)
    log(f"[market] cleaned {inst if inst != C.DEFAULT_INSTRUMENT else ''} {day}: {cb.quality['snapshots']:,} snapshots, {tq.get('rows', 0):,} trades, "
        f"bad={cb.quality['bad_snapshots']} crossed={cb.quality['crossed_snapshots']} locked={cb.quality['locked_snapshots']} "
        f"dup_snap={cb.quality['duplicate_snapshots']} max_gap={cb.quality['max_interval_s']}s; "
        f"{mq.get('raw_rows', 0):,} mark, {oq.get('rows', 0):,} OI rows")
    return {"quality": meta, "cached": False}


def load_day(day: str, kind: str, inst: str = C.DEFAULT_INSTRUMENT) -> pl.DataFrame:
    return pl.read_parquet(market_dir(inst) / f"{kind}_{day}.parquet")
