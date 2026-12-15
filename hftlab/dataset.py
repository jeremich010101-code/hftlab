"""Prepared-dataset pipeline: cleaned market data -> per-day feature / label-input / sequence caches -> manifest.

Cache layers (each keyed by a stable hash of its config + code version + raw-file identity of the
3 days it reads, so changing raw files, config, or the version constants invalidates them):
  lab/prepared/market/<MARKET_VERSION>/            cleaned snapshots, trades, mark (market.py)
  lab/prepared/features/<fkey>/<day>.parquet      causal tabular features
  lab/prepared/labels/<lkey>/<day>.parquet        forward min-ask per horizon + validity (label inputs)
  lab/prepared/seq/<skey>/<day>.parquet           sequence base grid
  lab/prepared/datasets/<dataset_id>/manifest.json  training-ready manifest (files, coverage, quality, prevalence)
Labels for a (target, horizon) pair are a strict comparison against the cached forward min-ask and
are computed on load (`load_dataset`); prevalence for every pair is stored in the manifest.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from . import config as C
from . import market as M
from .features import build_day
from .labels import OUT_TP, BracketBook, bracket_outcome, label_from_min_ask, label_rise_from_max_bid


class Cancelled(Exception):
    pass


def _utc(ts: str) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def period_ms(cfg: C.DatasetConfig) -> tuple[int, int]:
    return int(_utc(cfg.start).value // 10**6), int(_utc(cfg.end).value // 10**6)


def days_in(cfg: C.DatasetConfig) -> list[str]:
    s, e = _utc(cfg.start), _utc(cfg.end)
    d, out = s.normalize(), []
    while d < e:
        out.append(d.strftime("%Y-%m-%d"))
        d += pd.Timedelta(days=1)
    return out


def keys(cfg: C.DatasetConfig) -> dict:
    fk = cfg.feature_key()
    lk = {"v": C.LABEL_VERSION, "clock": cfg.clock, "sampling": cfg.sampling, "step": cfg.sample_step_s,
          "horizons": cfg.horizons_s, "q": cfg.quality.model_dump()} | cfg.inst_key()
    sk = {"v": C.SEQ_VERSION, "clock": cfg.clock, "res": cfg.seq_resolution_s, "depth": cfg.depth_levels,
          "q": cfg.quality.model_dump()} | cfg.inst_key()
    return {"features": C.stable_hash(fk), "labels": C.stable_hash(lk), "seq": C.stable_hash(sk),
            "_features": fk, "_labels": lk, "_seq": sk}


def _dirs(k: dict) -> dict:
    out = {n: C.PREP_DIR / n / k[n] for n in ("features", "labels", "seq")}
    for p in out.values():
        p.mkdir(parents=True, exist_ok=True)
    return out


def _ident3(day: str, inst: str = C.DEFAULT_INSTRUMENT) -> dict:
    d0 = datetime.strptime(day, "%Y-%m-%d")
    return {(d0 + timedelta(days=i)).strftime("%Y-%m-%d"): M.raw_identity((d0 + timedelta(days=i)).strftime("%Y-%m-%d"), inst=inst)
            for i in (-1, 0, 1)}



def cache_status(cfg: C.DatasetConfig) -> dict:
    k = keys(cfg)
    dirs = {n: C.PREP_DIR / n / k[n] for n in ("features", "labels", "seq")}
    avail = set(M.raw_days(inst=cfg.instrument))
    days = [d for d in days_in(cfg) if d in avail]
    cached = 0
    for d in days:
        ok = True
        for n, p in dirs.items():
            mp = p / f"{d}.json"
            if not (p / f"{d}.parquet").exists() or not mp.exists() or json.loads(mp.read_text()).get("identity") != _ident3(d, cfg.instrument):
                ok = False
        cached += ok
    man = C.PREP_DIR / "datasets" / cfg.dataset_id() / "manifest.json"
    return {"dataset_id": cfg.dataset_id(), "days_requested": len(days_in(cfg)), "days_with_data": len(days),
            "days_cached": cached, "manifest": man.exists(), "keys": {n: k[n] for n in ("features", "labels", "seq")}}


def prepare(cfg: C.DatasetConfig, log=print, progress=lambda frac, msg: None, should_cancel=lambda: False) -> dict:
    """Prepare (or reuse) all cache layers for the dataset period and write the manifest."""
    C.ensure_dirs()
    t_start = time.time()
    k = keys(cfg)
    dirs = _dirs(k)
    avail = set(M.raw_days(inst=cfg.instrument))
    days_all = days_in(cfg)
    days = [d for d in days_all if d in avail]
    missing = [d for d in days_all if d not in avail]
    if not days:
        raise ValueError(f"No raw order-book data for {cfg.start} .. {cfg.end}. Available for {cfg.instrument}: "
                         f"{M.available_range(inst=cfg.instrument)['first']} .. {M.available_range(inst=cfg.instrument)['last']}")
    if missing:
        log(f"[prepare] WARNING: {len(missing)} requested day(s) have no raw data: {missing[:10]}{' ...' if len(missing) > 10 else ''}")
    log(f"[prepare] dataset {cfg.dataset_id()} [{cfg.instrument}]: {len(days)} day(s) {days[0]}..{days[-1]}, clock={cfg.clock}, "
        f"sampling={cfg.sampling}/{cfg.sample_step_s}s, depth={cfg.depth_levels}, groups={cfg.feature_groups}")
    day_info = {}
    for i, d in enumerate(days):
        if should_cancel():
            raise Cancelled("dataset preparation cancelled")
        ident = _ident3(d, cfg.instrument)
        metas = {n: dirs[n] / f"{d}.json" for n in dirs}
        if all(m.exists() and (dirs[n] / f"{d}.parquet").exists() and json.loads(m.read_text()).get("identity") == ident
               for n, m in metas.items()):
            day_info[d] = json.loads(metas["features"].read_text())["info"]
            progress((i + 1) / len(days), f"{d} cached")
            log(f"[prepare] {d}: cached ({day_info[d]['decisions']:,} decisions)")
            continue
        t0 = time.time()
        res = build_day(d, cfg, log=log)
        if res is None:
            log(f"[prepare] {d}: no usable book data, skipped")
            continue
        feats, fwd, seq, info = res
        for n, df in (("features", feats), ("labels", fwd), ("seq", seq)):
            tmp = dirs[n] / f"{d}.parquet.tmp"
            df.write_parquet(tmp)
            tmp.replace(dirs[n] / f"{d}.parquet")
            metas[n].write_text(json.dumps({"identity": ident, "key": k[f"_{n}"], "info": info}, default=str))
        day_info[d] = info
        progress((i + 1) / len(days), f"{d} built")
        log(f"[prepare] {d}: built {info['decisions']:,} decisions, {feats.width} cols in {time.time() - t0:.1f}s")
    manifest = summarize(cfg, k, dirs, day_info, missing)
    manifest["prep_seconds"] = round(time.time() - t_start, 1)
    out = C.PREP_DIR / "datasets" / cfg.dataset_id()
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
    log(f"[prepare] done: {manifest['rows_total']:,} decisions, {manifest['rows_valid_now']:,} with fresh book; "
        f"manifest {out / 'manifest.json'}")
    return manifest


def summarize(cfg, k, dirs, day_info, missing) -> dict:
    s_ms, e_ms = period_ms(cfg)
    days = sorted(day_info)
    lab = pl.concat([pl.read_parquet(dirs["labels"] / f"{d}.parquet") for d in days])
    fe = pl.concat([pl.read_parquet(dirs["features"] / f"{d}.parquet", columns=["t", "bid", "ask", "valid_now"]) for d in days])
    m = (fe["t"] >= s_ms) & (fe["t"] < e_ms)
    fe, lab = fe.filter(m), lab.filter(m)
    t = fe["t"].to_numpy()
    prevalence, prevalence_rise, usable = {}, {}, {}
    for H in cfg.horizons_s:
        v = lab[f"fwd_valid_{H}"].to_numpy() & (t + H * 1000 <= e_ms)
        usable[str(H)] = int(v.sum())
        prevalence[str(H)], prevalence_rise[str(H)] = {}, {}
        for d in C.TARGET_BPS_OPTIONS:
            y = label_from_min_ask(fe["bid"].to_numpy(), lab[f"fwd_min_ask_{H}"].to_numpy(), v, d)
            prevalence[str(H)][str(d)] = float(np.nanmean(y)) if v.any() else None
            yr = label_rise_from_max_bid(fe["ask"].to_numpy(), lab[f"fwd_max_bid_{H}"].to_numpy(), v, d)
            prevalence_rise[str(H)][str(d)] = float(np.nanmean(yr)) if v.any() else None
        reasons = lab[f"fwd_reason_{H}"].to_numpy()
        usable[f"{H}_invalid_reasons"] = {"no_prior_book": int((reasons == 1).sum()), "truncated": int((reasons == 2).sum()),
                                          "empty_window": int((reasons == 3).sum()), "gap": int((reasons == 4).sum()),
                                          "stale_book_at_t": int((reasons == 5).sum()),
                                          "past_period_end": int((lab[f"fwd_valid_{H}"].to_numpy() & ~v).sum())}
    qkeys = ["snapshots", "bad_snapshots", "crossed_snapshots", "locked_snapshots", "duplicate_snapshots",
             "nonpositive_price_rows", "nonpositive_qty_rows", "short_book_snapshots", "unparseable_values"]
    q_total = {q: int(sum((day_info[d]["quality"].get("book", {}) or {}).get(q, 0) or 0 for d in days)) for q in qkeys}
    per_day = []
    for d in days:
        b = day_info[d]["quality"].get("book", {})
        per_day.append({"day": d, "decisions": day_info[d]["decisions"], "valid_now": day_info[d]["valid_now"],
                        "snapshots": b.get("snapshots"), "median_interval_s": b.get("median_interval_s"),
                        "max_interval_s": b.get("max_interval_s"), "dup_snap": b.get("duplicate_snapshots"),
                        "crossed": b.get("crossed_snapshots"), "locked": b.get("locked_snapshots"),
                        "bad": b.get("bad_snapshots"), "trades": day_info[d]["quality"].get("trades", {}).get("rows")})
    warnings = []
    if missing:
        warnings.append(f"{len(missing)} requested day(s) without raw data: {missing[:10]}")
    big_gaps = [p["day"] for p in per_day if (p["max_interval_s"] or 0) > cfg.quality.max_gap_s]
    if big_gaps:
        warnings.append(f"{len(big_gaps)} day(s) contain snapshot gaps > {cfg.quality.max_gap_s}s (label windows over them are invalid)")
    iv = [p["median_interval_s"] for p in per_day if p["median_interval_s"]]
    if iv and max(iv) / max(min(iv), 1e-9) > 3:
        warnings.append(f"Snapshot cadence changes within the period (median interval {min(iv):.2f}s .. {max(iv):.2f}s); "
                        "short horizons are observed much more coarsely in slow-cadence periods")
    note = C.INSTRUMENTS[cfg.instrument].get("book_note")
    if note:
        warnings.append(f"{cfg.instrument}: {note}; book-update intensity / churn features count changes between kept snapshots")
    fw = json.loads((dirs["features"] / f"{days[0]}.json").read_text())["info"]["feature_windows"]
    return {"dataset_id": cfg.dataset_id(), "created_utc": datetime.now(timezone.utc).isoformat(), "instrument": cfg.instrument,
            "config": cfg.model_dump(), "keys": {n: k[n] for n in ("features", "labels", "seq")},
            "versions": {"market": C.MARKET_VERSION, "features": C.FEATURE_VERSION, "labels": C.LABEL_VERSION, "seq": C.SEQ_VERSION},
            "fingerprint": C.stable_hash({d: _ident3(d, cfg.instrument) for d in days}),
            "period": {"start_ms": s_ms, "end_ms": e_ms, "start": cfg.start, "end": cfg.end},
            "days": days, "missing_days": missing, "rows_total": int(len(t)), "rows_valid_now": int(fe["valid_now"].sum()),
            "usable_by_horizon": usable, "prevalence": prevalence, "prevalence_rise": prevalence_rise, "quality_totals": q_total, "per_day": per_day,
            "feature_windows": fw, "warnings": warnings,
            "seq_resolution_s": cfg.seq_resolution_s}


def load_manifest(dataset_id: str) -> dict:
    if not dataset_id.replace("_", "").isalnum():
        raise ValueError("invalid dataset id")
    p = C.PREP_DIR / "datasets" / dataset_id / "manifest.json"
    if not p.exists():
        raise FileNotFoundError(f"dataset {dataset_id} is not prepared")
    return json.loads(p.read_text())


def list_datasets() -> list[dict]:
    out = []
    for p in sorted((C.PREP_DIR / "datasets").glob("*/manifest.json")):
        m = json.loads(p.read_text())
        out.append({k: m[k] for k in ("dataset_id", "created_utc", "period", "rows_total", "rows_valid_now", "days", "warnings")} |
                   {"config": m["config"], "n_days": len(m["days"]), "instrument": m.get("instrument", C.DEFAULT_INSTRUMENT)})
    return out


def _top_of_book(cfg: C.DatasetConfig, day: str) -> pl.DataFrame:
    """Valid top-of-book snapshots (t, bid, ask) of one day on the dataset clock, cleaned exactly like
    features.load_context (bad/crossed [+locked] removed, duplicate timestamps keep the last)."""
    tcol = "t_rx" if cfg.clock == "received" else "t_ex"
    M.ensure_clean_day(day, log=lambda *_: None, inst=cfg.instrument)
    b = pl.read_parquet(M.market_dir(cfg.instrument) / f"book_{day}.parquet", columns=[tcol, "bp0", "ap0", "bad", "crossed", "locked"])
    inval = b["bad"] | b["crossed"]
    if cfg.quality.drop_locked:
        inval = inval | b["locked"]
    return b.filter(~inval).sort(tcol, maintain_order=True).select(pl.col(tcol).alias("t"), pl.col("bp0").alias("bid"),
                                                                    pl.col("ap0").alias("ask"))


def bracket_labels(manifest: dict, t: np.ndarray, bid: np.ndarray, ask: np.ndarray, valid: np.ndarray, target_bps: float,
                   horizon_s: int, stop_mult, entry_book: str = "asof", latency_ms: int = 0) -> dict:
    """Bracket outcomes for both sides on rows `t` (sorted). Per UTC day, uses that day's and the next day's valid
    snapshots (H <= 1200 s). Invalid rows get outcome -1 and NaN labels. Returns y_fall, y_rise (float, NaN invalid),
    out_fall, out_rise (int8: 0 tp, 1 sl, 2 timeout, -1 invalid), gross_fall_bps, gross_rise_bps (touch-to-touch).

    entry_book = "asof": reference = bid_t / ask_t of the decision row (as-of book), window (t, t+H].
    entry_book = "next": reference = bid / ask of the first snapshot after both t and t + latency_ms (the snapshot the
    backtest entry fills on), window (t_entry, t_entry+H]; rows without such a snapshot within the stale limit are
    invalid (NaN). This removes the stale-snapshot leak: the as-of book can be seconds older than the trade features."""
    cfg = C.DatasetConfig(**manifest["config"])
    avail = set(M.raw_days(inst=cfg.instrument))
    n = len(t)
    res = {"y_fall": np.full(n, np.nan), "y_rise": np.full(n, np.nan), "out_fall": np.full(n, -1, np.int8),
           "out_rise": np.full(n, -1, np.int8), "gross_fall_bps": np.full(n, np.nan), "gross_rise_bps": np.full(n, np.nan)}
    day_ms = 86_400_000
    dkey = t // day_ms
    for d in np.unique(dkey[valid]):
        rows = np.flatnonzero((dkey == d) & valid)
        ds = [pd.Timestamp(int(x) * day_ms, unit="ms", tz="UTC").strftime("%Y-%m-%d") for x in (d, d + 1)]
        parts = [_top_of_book(cfg, x) for x in ds if x in avail]
        b = pl.concat(parts).unique("t", keep="last", maintain_order=True).sort("t")
        bk = BracketBook(b["t"].to_numpy(), b["bid"].to_numpy(), b["ask"].to_numpy())
        tr, rb, ra = t[rows], bid[rows], ask[rows]
        if entry_book == "next":
            tt = tr + int(latency_ms)
            k = np.maximum(np.searchsorted(bk.t, tt, side="left"), np.searchsorted(bk.t, tr, side="right"))
            kc = np.clip(k, 0, len(bk.t) - 1)
            ok = (k < len(bk.t)) & (bk.t[kc] - tt <= cfg.quality.stale_s * 1000)
            rows, tr, rb, ra = rows[ok], bk.t[kc][ok], bk.bid[kc][ok], bk.ask[kc][ok]
        for side, ref, key in ((-1, rb, "fall"), (1, ra, "rise")):
            o = bracket_outcome(bk, tr, ref, horizon_s * 1000, target_bps, stop_mult, side)
            res[f"out_{key}"][rows] = o["outcome"]
            res[f"gross_{key}_bps"][rows] = o["gross_bps"]
            y = (o["outcome"] == OUT_TP).astype(float)
            y[o["outcome"] < 0] = np.nan       # empty window: cannot happen for touch-valid rows, kept defensive
            res[f"y_{key}"][rows] = y
    return res


def load_dataset(manifest: dict, target_bps: float, horizon_s: int, lookback_s: int, side: str = "fall",
                 kind: str = "touch", stop_mult=None, decision_step_s: int | None = None, entry_book: str = "asof",
                 latency_ms: int = 0) -> dict:
    """Training frame for one (target, horizon, look-back). Rows: valid label AND fresh book AND enough history
    (AND on the `decision_step_s` grid if given).

    kind: "touch" (legacy target-touch label) or "bracket" (target before stop within H; see labels.py).
    side: "fall" -> y = fall label (default); "rise" -> y = rise label; "both" -> y = fall label and
    y_rise = rise label (same rows: both labels share the validity rules).
    Returns dict with X (pd.DataFrame), y, [y_rise], y_fall, t, bid, ask, feature_names, excluded counts; for
    bracket also out_fall / out_rise (0 tp, 1 sl, 2 timeout) and gross_fall_bps / gross_rise_bps, plus the touch
    labels (touch_fall / touch_rise) for comparison. entry_book / latency_ms: bracket label reference (see bracket_labels);
    the touch label always uses the as-of book.
    """
    k = manifest["keys"]
    days = manifest["days"]
    fdir, ldir = C.PREP_DIR / "features" / k["features"], C.PREP_DIR / "labels" / k["labels"]
    fw = manifest["feature_windows"]
    cols = [c for c, w in fw.items() if w <= lookback_s]
    fe = pl.concat([pl.read_parquet(fdir / f"{d}.parquet", columns=["t", "bid", "ask", "since_gap_s", "valid_now"] + cols)
                    for d in days])
    lab = pl.concat([pl.read_parquet(ldir / f"{d}.parquet", columns=["t", f"fwd_min_ask_{horizon_s}", f"fwd_end_ask_{horizon_s}",
                                                                      f"fwd_max_bid_{horizon_s}", f"fwd_valid_{horizon_s}"]) for d in days])
    s_ms, e_ms = manifest["period"]["start_ms"], manifest["period"]["end_ms"]
    t = fe["t"].to_numpy()
    inper = (t >= s_ms) & (t < e_ms)
    lv = lab[f"fwd_valid_{horizon_s}"].to_numpy() & (t + horizon_s * 1000 <= e_ms)
    hist = fe["since_gap_s"].to_numpy() >= lookback_s
    fresh = fe["valid_now"].to_numpy()
    on_grid = np.ones(len(t), bool) if not decision_step_s else (t % (decision_step_s * 1000) == 0)
    keep = inper & lv & hist & fresh & on_grid
    excl = {"outside_period": int((~inper).sum()), "invalid_label_window": int((inper & ~lv).sum()),
            "stale_book": int((inper & lv & ~fresh).sum()), "insufficient_history": int((inper & lv & fresh & ~hist).sum()),
            "off_decision_grid": int((inper & lv & fresh & hist & ~on_grid).sum())}
    bid = fe["bid"].to_numpy()
    ask = fe["ask"].to_numpy()
    touch_fall = label_from_min_ask(bid, lab[f"fwd_min_ask_{horizon_s}"].to_numpy(), lv, target_bps)
    touch_rise = label_rise_from_max_bid(ask, lab[f"fwd_max_bid_{horizon_s}"].to_numpy(), lv, target_bps)
    extra = {}
    if kind == "bracket":
        br = bracket_labels(manifest, t, bid, ask, keep, target_bps, horizon_s, stop_mult, entry_book, latency_ms)
        y_fall, y_rise = br["y_fall"], br["y_rise"]
        keep &= np.isfinite(y_fall) & np.isfinite(y_rise)
        extra = {k2: br[k2][keep] for k2 in ("out_fall", "out_rise", "gross_fall_bps", "gross_rise_bps")}
        extra |= {"touch_fall": touch_fall[keep].astype(np.int8), "touch_rise": touch_rise[keep].astype(np.int8)}
    else:
        y_fall, y_rise = touch_fall, touch_rise
    y = y_rise if side == "rise" else y_fall
    X = fe.select(cols).to_pandas()
    fwd_drop = (bid - lab[f"fwd_min_ask_{horizon_s}"].to_numpy()) / bid * 1e4
    fwd_rise = (lab[f"fwd_max_bid_{horizon_s}"].to_numpy() - ask) / ask * 1e4
    return {"X": X[keep].reset_index(drop=True), "y": y[keep].astype(np.int8), "y_fall": y_fall[keep].astype(np.int8),
            "y_rise": y_rise[keep].astype(np.int8), "side": side, "kind": kind, "t": t[keep], "bid": bid[keep], "ask": ask[keep],
            "fwd_drop_bps": fwd_drop[keep], "fwd_rise_bps": fwd_rise[keep],
            "feature_names": cols, "excluded": excl, "rows_in_period": int(inper.sum()), "kept": int(keep.sum())} | extra


def load_sequence_grid(manifest: dict) -> pl.DataFrame:
    sdir = C.PREP_DIR / "seq" / manifest["keys"]["seq"]
    g = pl.concat([pl.read_parquet(sdir / f"{d}.parquet") for d in manifest["days"]])
    return g.unique("t", keep="first").sort("t")


def load_book_window(manifest: dict, t0: int, t1: int) -> dict:
    """Valid cleaned snapshots with time in [t0, t1] for the backtest (full depth), chosen clock."""
    cfg = C.DatasetConfig(**manifest["config"])
    d0 = pd.Timestamp(t0, unit="ms", tz="UTC").normalize()
    d1 = pd.Timestamp(t1, unit="ms", tz="UTC").normalize()
    avail = set(M.raw_days(inst=cfg.instrument))
    parts = []
    d = d0
    while d <= d1:
        ds = d.strftime("%Y-%m-%d")
        if ds in avail:
            M.ensure_clean_day(ds, log=lambda *_: None, inst=cfg.instrument)
            parts.append(M.load_day(ds, "book", cfg.instrument))
        d += pd.Timedelta(days=1)
    if not parts:   # no raw data in the requested range: empty book (the backtest skips such signals)
        e2 = np.empty((0, 20))
        return {"t": np.empty(0, np.int64), "bp": e2, "bq": e2, "ap": e2, "aq": e2, "mk_t": np.empty(0, np.int64),
                "mk_fund": np.empty(0), "max_gap_ms": cfg.quality.max_gap_s * 1000}
    b = pl.concat(parts, how="vertical_relaxed")
    tcol = "t_rx" if cfg.clock == "received" else "t_ex"
    inval = b["bad"] | b["crossed"]
    if cfg.quality.drop_locked:
        inval = inval | b["locked"]
    b = b.filter(~inval & (pl.col(tcol) >= t0) & (pl.col(tcol) <= t1)).sort(tcol).unique(tcol, keep="last", maintain_order=True)
    marks = []
    d = d0
    while d <= d1:
        ds = d.strftime("%Y-%m-%d")
        if ds in avail:
            marks.append(M.load_day(ds, "mark", cfg.instrument))
        d += pd.Timedelta(days=1)
    mk = pl.concat(marks).sort("t_rx") if marks else pl.DataFrame({"t_rx": [], "funding": []})
    return {"t": b[tcol].to_numpy().astype(np.int64),
            "bp": b.select([f"bp{i}" for i in range(20)]).to_numpy(), "bq": np.nan_to_num(b.select([f"bq{i}" for i in range(20)]).to_numpy()),
            "ap": b.select([f"ap{i}" for i in range(20)]).to_numpy(), "aq": np.nan_to_num(b.select([f"aq{i}" for i in range(20)]).to_numpy()),
            "mk_t": mk["t_rx"].to_numpy().astype(np.int64), "mk_fund": mk["funding"].to_numpy().astype(float),
            "max_gap_ms": cfg.quality.max_gap_s * 1000}
