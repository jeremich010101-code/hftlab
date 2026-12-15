"""Causal feature engineering, forward-window label inputs and the sequence base grid.

Per UTC day d, the cleaned snapshots of d-1, d and d+1 are concatenated (context), so rolling
windows at the start of a day see the previous day's book, and label windows at the end of a day see
the next day's book. Only VALID snapshots (not bad / crossed, and not locked if configured) are used.

Causality rules
  * Decision time T (ms, chosen clock). The book at T is the last valid snapshot with time <= T.
  * Snapshot-level rolling quantities are cumulative sums over snapshots with time <= T, looked up by
    searchsorted(side='right') -> nothing after T is ever touched.
  * Trade windows use trades with time in (T - w, T].
  * Funding / basis use the last mark update received <= T.
  * The base grid used for realized volatility and sequences has points g = k * r; the value at g is
    the book as of g. A decision at T uses base points <= T only.
  * Forward quantities (fwd_*) are LABEL INPUTS and DIAGNOSTICS ONLY and live in a separate file;
    the training code never reads them as features.

Feature naming: `<name>` for instantaneous features, `<name>_w<sec>` for past-window features. The
window of every feature is recorded in the manifest so experiments can restrict to look-back L.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import polars as pl

from . import config as C
from . import market as M
from . import orderflow as OF
from .labels import forward_min_ask

DAY_MS = 86_400_000
US_OPEN_H, US_CLOSE_H = 13.5, 20.0  # 09:30-16:00 New York in UTC during US daylight time (approximation, see README)


def _day_start_ms(day: str) -> int:
    return int(datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000)


def _shift(day: str, n: int) -> str:
    return (datetime.strptime(day, "%Y-%m-%d") + timedelta(days=n)).strftime("%Y-%m-%d")


def load_context(day: str, cfg: C.DatasetConfig, log=print) -> dict:
    """Valid snapshots (as numpy), trades and mark data for [d - 1 day, d + 2 days)."""
    avail = set(M.raw_days(inst=cfg.instrument))
    books, trades, marks, ois, qual = [], [], [], [], {}
    for k in (-1, 0, 1):
        dd = _shift(day, k)
        if dd not in avail:
            continue
        r = M.ensure_clean_day(dd, log=log, inst=cfg.instrument)
        if k == 0:
            qual = r["quality"]
        books.append(M.load_day(dd, "book", cfg.instrument))
        trades.append(M.load_day(dd, "trades", cfg.instrument))
        marks.append(M.load_day(dd, "mark", cfg.instrument))
        ois.append(M.load_day(dd, "oi", cfg.instrument))
    if not books:
        return {}
    b = pl.concat(books, how="vertical_relaxed")
    tcol = "t_rx" if cfg.clock == "received" else "t_ex"
    inval = b["bad"] | b["crossed"]
    if cfg.quality.drop_locked:
        inval = inval | b["locked"]
    b = b.filter(~inval).sort(tcol, maintain_order=True)
    # identical timestamps (possible on the exchange clock): keep the last one received
    b = b.unique(tcol, keep="last", maintain_order=True)
    L = cfg.depth_levels
    ctx = {"t": b[tcol].to_numpy().astype(np.int64), "t_rx": b["t_rx"].to_numpy(), "t_ex": b["t_ex"].to_numpy(),
           "bp": b.select([f"bp{i}" for i in range(L)]).to_numpy(), "bq": b.select([f"bq{i}" for i in range(L)]).to_numpy(),
           "ap": b.select([f"ap{i}" for i in range(L)]).to_numpy(), "aq": b.select([f"aq{i}" for i in range(L)]).to_numpy(),
           "locked": b["locked"].to_numpy(), "quality": qual}
    tr = pl.concat(trades, how="vertical_relaxed")
    ttc = "t_rx" if cfg.clock == "received" else "t_ex"
    tr = tr.sort(ttc)
    ctx["tr_t"] = tr[ttc].to_numpy().astype(np.int64)
    ctx["tr_p"], ctx["tr_q"], ctx["tr_s"] = tr["price"].to_numpy(), tr["qty"].to_numpy(), tr["sign"].to_numpy().astype(float)
    mk = pl.concat(marks, how="vertical_relaxed").sort("t_rx")
    ctx["mk_t"] = mk["t_rx"].to_numpy().astype(np.int64)
    ctx["mk_mark"], ctx["mk_index"], ctx["mk_fund"] = mk["mark"].to_numpy(), mk["index"].to_numpy(), mk["funding"].to_numpy()
    oi = pl.concat(ois, how="vertical_relaxed").sort("t_rx").unique("t_rx", keep="last", maintain_order=True)
    ctx["oi_t"], ctx["oi_v"] = oi["t_rx"].to_numpy().astype(np.int64), oi["oi"].to_numpy().astype(float)
    return ctx


def _asof_val(src_t, src_v, T, max_age_ms=None):
    """Value of the last source row with time <= T (NaN if none, or older than max_age_ms)."""
    if len(src_t) == 0:
        return np.full(len(T), np.nan)
    k = np.searchsorted(src_t, T, side="right") - 1
    ok = k >= 0
    kc = np.clip(k, 0, None)
    if max_age_ms is not None:
        ok &= (T - src_t[kc]) <= max_age_ms
    return np.where(ok, src_v[kc], np.nan)


def _age_s(src_t, T):
    if len(src_t) == 0:
        return np.full(len(T), np.nan)
    k = np.searchsorted(src_t, T, side="right") - 1
    return np.where(k >= 0, (T - src_t[np.clip(k, 0, None)]) / 1000.0, np.nan)


def _nanfill_book(q):
    return np.nan_to_num(q, nan=0.0)


def snapshot_quantities(ctx: dict) -> dict:
    """Per-snapshot instantaneous quantities (index aligned with ctx['t'])."""
    bp, ap = ctx["bp"], ctx["ap"]
    bq, aq = _nanfill_book(ctx["bq"]), _nanfill_book(ctx["aq"])
    b0, a0 = bp[:, 0], ap[:, 0]
    mid = (b0 + a0) / 2
    s = {"bid": b0, "ask": a0, "mid": mid, "bq0": bq[:, 0], "aq0": aq[:, 0]}
    s["spread"] = a0 - b0
    s["spread_bps"] = s["spread"] / mid * 1e4
    with np.errstate(invalid="ignore", divide="ignore"):
        micro = (b0 * aq[:, 0] + a0 * bq[:, 0]) / (bq[:, 0] + aq[:, 0])
        s["micro_bps"] = (micro - mid) / mid * 1e4
        L = bp.shape[1]
        for lv in sorted({1, 3, 5, L}):
            if lv > L:
                continue
            B, A = bq[:, :lv].sum(1), aq[:, :lv].sum(1)
            s[f"obi_l{lv}"] = (B - A) / (B + A)
            s[f"depth_ratio_l{lv}"] = np.log(B / A)
            s[f"log_depth_l{lv}"] = np.log1p(B + A)
        # original-repo weighted imbalance (weights over levels 1-3), e.g. W_A_B_910
        for name, w in (("obi_w910", (0.9, 0.1, 0.0)), ("obi_w721", (0.7, 0.2, 0.1)), ("obi_w532", (0.5, 0.3, 0.2))):
            if L >= 3:
                wb = bq[:, 0] * w[0] + bq[:, 1] * w[1] + bq[:, 2] * w[2]
                wa = aq[:, 0] * w[0] + aq[:, 1] * w[1] + aq[:, 2] * w[2]
                s[name] = (wb - wa) / (wb + wa)
        # depth shape: cumulative depth within k bps of mid; slope = depth per bps; book width
        db = (mid[:, None] - bp) / mid[:, None] * 1e4
        da = (ap - mid[:, None]) / mid[:, None] * 1e4
        for k in (1, 2, 5):
            s[f"bid_depth_{k}bps"] = np.log1p(np.where(db <= k, bq, 0).sum(1))
            s[f"ask_depth_{k}bps"] = np.log1p(np.where(da <= k, aq, 0).sum(1))
        s["bid_width_bps"] = np.nanmax(db, axis=1)
        s["ask_width_bps"] = np.nanmax(da, axis=1)
        s["bid_slope"] = bq.sum(1) / np.maximum(s["bid_width_bps"], 1e-6)
        s["ask_slope"] = aq.sum(1) / np.maximum(s["ask_width_bps"], 1e-6)
        s["slope_ratio"] = np.log(s["bid_slope"] / s["ask_slope"])
    # quote-based L1 order-flow imbalance (Cont, Kukanov & Stoikov 2014); quote changes, NOT trades
    pb, pa = np.r_[b0[0], b0[:-1]], np.r_[a0[0], a0[:-1]]
    qb, qa = np.r_[bq[0, 0], bq[:-1, 0]], np.r_[aq[0, 0], aq[:-1, 0]]
    e = (bq[:, 0] * (b0 >= pb) - qb * (b0 <= pb)) - (aq[:, 0] * (a0 <= pa) - qa * (a0 >= pa))
    e[0] = 0.0
    s["ofi_e"] = e
    s["l1_change"] = np.r_[0, ((np.diff(b0) != 0) | (np.diff(a0) != 0) | (np.diff(bq[:, 0]) != 0) | (np.diff(aq[:, 0]) != 0)).astype(float)]
    return s


def _window_sum(cum_t: np.ndarray, cum: np.ndarray, T: np.ndarray, w_ms: int) -> np.ndarray:
    """Sum of x over events with time in (T - w, T]; cum = r_[0, cumsum(x)] aligned to sorted cum_t."""
    hi = np.searchsorted(cum_t, T, side="right")
    lo = np.searchsorted(cum_t, T - w_ms, side="right")
    return cum[hi] - cum[lo]


def deep_bands(L: int) -> list[tuple[str, int, int]]:
    """Level bands for deep-book features: top 5 levels and the levels below them (if loaded)."""
    top = min(5, L)
    return [(f"l1_{top}", 0, top)] + ([(f"l6_{L}", 5, L)] if L > 5 else [])


def deep_book_quantities(ctx: dict) -> dict:
    """Per-snapshot inputs of the deep_book group, per level band:
    ofi   multi-level order-flow imbalance (Cont-Kukanov-Stoikov per level, summed over the band's levels):
          bid level i adds q_i if its price rose or stayed, removes the previous q_i if it fell or stayed;
          the ask side mirrors it with the opposite sign. Quote changes only, not trades.
    B, A  resting bid / ask quantity in the band
    churn |dB| + |dA| between consecutive snapshots (liquidity added + pulled, net of each side)."""
    bp, ap = ctx["bp"], ctx["ap"]
    bq, aq = _nanfill_book(ctx["bq"]), _nanfill_book(ctx["aq"])
    prev = lambda x: np.vstack([x[:1], x[:-1]])
    pbp, pap, pbq, paq = prev(bp), prev(ap), prev(bq), prev(aq)
    with np.errstate(invalid="ignore"):
        e = (bq * (bp >= pbp) - pbq * (bp <= pbp)) - (aq * (ap <= pap) - paq * (ap >= pap))
    e[0] = 0.0
    out = {}
    for name, lo, hi in deep_bands(bp.shape[1]):
        B, A = bq[:, lo:hi].sum(1), aq[:, lo:hi].sum(1)
        churn = np.r_[0.0, np.abs(np.diff(B)) + np.abs(np.diff(A))]
        out[name] = {"ofi": e[:, lo:hi].sum(1), "B": B, "A": A, "churn": churn}
    return out


def _deep_book_features(ctx, st, T, k, windows, add):
    """deep_book group (all columns prefixed db_). Instant: imbalance of each band at T (db_obi_<band>). Per past window w (every raw snapshot in (T-w, T]
    or the book as of T-w; nothing after T):
      db_mofi_<band>_w   multi-level OFI summed over the window / mean band depth in the window
      churn_<band>_w  liquidity added+pulled in the window / mean band depth
      bid_chg_<band>_w, ask_chg_<band>_w  log change of resting bid / ask quantity, T-w -> T
      obi_chg_<band>_w  change of the band imbalance, T-w -> T"""
    dq = deep_book_quantities(ctx)
    cnt_c = np.r_[0, np.arange(1, len(st) + 1)]
    for band, q in dq.items():
        B, A = q["B"], q["A"]
        with np.errstate(invalid="ignore", divide="ignore"):
            obi = np.where(B + A > 0, (B - A) / (B + A), 0.0)
        lB, lA = np.log1p(B), np.log1p(A)
        add(f"db_obi_{band}", obi[k])
        c_ofi, c_ch, c_d = (np.r_[0, np.cumsum(x)] for x in (q["ofi"], q["churn"], B + A))
        for w in windows:
            wm = w * 1000
            n = np.maximum(_window_sum(st, cnt_c, T, wm), 1)
            avgd = np.maximum(_window_sum(st, c_d, T, wm) / n, 1e-9)
            add(f"db_mofi_{band}_w{w}", _window_sum(st, c_ofi, T, wm) / avgd, w)
            add(f"db_churn_{band}_w{w}", _window_sum(st, c_ch, T, wm) / avgd, w)
            kb = np.searchsorted(st, T - wm, side="right") - 1
            has = kb >= 0
            kbc = np.clip(kb, 0, None)
            add(f"db_bid_chg_{band}_w{w}", np.where(has, lB[k] - lB[kbc], np.nan), w)
            add(f"db_ask_chg_{band}_w{w}", np.where(has, lA[k] - lA[kbc], np.nan), w)
            add(f"db_obi_chg_{band}_w{w}", np.where(has, obi[k] - obi[kbc], np.nan), w)


def _orderflow_features(ctx, cfg, T, t0, windows, add):
    """orderflow group (prefix of_), trades only; the reference price is the last trade price at T (the book can be
    seconds old, see memory stale-book-leak). Distances are signed bps from that price (level - price).
      of_vp_<scope>_*   volume profile of trades in (start, T]: scope w<sec> = rolling window (>= 300 s),
                        sess = since 00:00 UTC, prev = the whole previous UTC day. Columns (orderflow.PROFILE_COLS):
                        poc/vah/val_dist_bps, va_width_bps, va_pos (0 = VAL, 1 = VAH), hvn_up/dn_bps and lvn_up/dn_bps
                        (distance to nearest HVN / LVN above / below; NaN if none), vol_at_px (smoothed volume at the
                        price / profile max: ~1 inside an HVN, ~0 inside an LVN), vol_skew (volume above - below) / total.
      of_fp_w<sec>_*    footprint of the window (FOOTPRINT_COLS): longest buy / sell diagonal imbalance stack,
                        net imbalance count per bin, POC position in the range, delta and volume share of the
                        highest / lowest price bin (absorption / exhaustion at the extremes).
      of_cvd_sess_imb   session cumulative delta / session volume.
      of_div_*_w<sec>   price/CVD divergence on the seq grid: pos_gap (price position - CVD position in the window
                        range), bear (CVD shortfall at a new price high / window volume), bull (mirror at a new low).
    Session / previous-session features are tagged window 0 (always available)."""
    p = cfg.orderflow_params()
    tt, px, tq, sg = ctx["tr_t"], ctx["tr_p"], ctx["tr_q"], ctx["tr_s"]
    n = len(T)
    kt = np.searchsorted(tt, T, side="right") - 1
    ref = np.where(kt >= 0, px[np.clip(kt, 0, None)], np.nan) if len(tt) else np.full(n, np.nan)
    noref = ~np.isfinite(ref)
    refc = np.where(noref, np.nanmedian(px) if len(px) else 1.0, ref)
    Ti = T.astype(np.int64)

    def profile(Tend, Tstart, w_tag, scope):
        bb = p["vp_bin_bps"]
        if len(tt):
            lb = OF.log_bins(px, bb)
            b0 = int(lb.min())
            tb, nb = lb - b0, int(lb.max() - b0 + 3)
            X = np.clip(OF.ref_pos(refc, bb, b0), -1e6, 1e6)
            out = OF.profile_scan(tt, tb, tq, nb, Tend, Tstart, X, p["va_frac"], p["hvn_k"], p["lvn_k"])
        else:
            out = np.full((n, len(OF.PROFILE_COLS)), np.nan)
        out[noref] = np.nan
        for j, c in enumerate(OF.PROFILE_COLS):
            v = out[:, j] * (bb if c.endswith("_bps") else 1.0)
            add(f"of_vp_{scope}_{c}", v, w_tag)

    for w in windows:
        if w >= 300:
            profile(Ti, Ti - w * 1000, w, f"w{w}")
    profile(Ti, np.full(n, t0 - 1, np.int64), 0, "sess")
    profile(np.full(n, t0 - 1, np.int64), np.full(n, t0 - 1 - DAY_MS, np.int64), 0, "prev")
    # footprint
    fb = p["fp_bin_bps"]
    if len(tt):
        lb = OF.log_bins(px, fb)
        b0 = int(lb.min())
        tb, nb = lb - b0, int(lb.max() - b0 + 1)
    for w in windows:
        if 30 <= w <= 300:
            out = OF.footprint_scan(tt, tb, tq, sg, nb, Ti, Ti - w * 1000, p["imb_ratio"]) if len(tt) else                 np.full((n, len(OF.FOOTPRINT_COLS)), np.nan)
            for j, c in enumerate(OF.FOOTPRINT_COLS):
                add(f"of_fp_w{w}_{c}", out[:, j], w)
    # cumulative delta
    c_sq, c_q = np.r_[0, np.cumsum(sg * tq)], np.r_[0, np.cumsum(tq)]
    hi = np.searchsorted(tt, T, side="right")
    lo = np.searchsorted(tt, t0 - 1, side="right")
    sv, vol = c_sq[hi] - c_sq[lo], c_q[hi] - c_q[lo]
    add("of_cvd_sess_imb", np.where(vol > 0, sv / np.maximum(vol, 1e-12), 0.0), 0)
    r = cfg.seq_resolution_s * 1000
    g = np.arange(t0 - (cfg.lookback_s + 60) * 1000 - (t0 % r), t0 + DAY_MS, r, dtype=np.int64)
    gh = np.searchsorted(tt, g, side="right")
    gpx = np.where(gh > 0, px[np.clip(gh - 1, 0, None)], np.nan) if len(tt) else np.full(len(g), np.nan)
    gcvd = c_sq[gh]
    gi = np.searchsorted(g, T, side="right") - 1
    for w in windows:
        if w >= 60:
            nstep = max(int(w * 1000 // r), 2)
            gvol = _window_sum(tt, c_q, g, w * 1000)
            dv = OF.divergence(gpx, gcvd, gvol, nstep)
            for nm in ("pos_gap", "bear", "bull"):
                add(f"of_div_{nm}_w{w}", dv[nm][gi], w)


def base_grid(ctx: dict, s: dict, t0: int, t1: int, r_ms: int) -> dict:
    """Regular grid g in [t0, t1) step r with as-of book values; NaN where no snapshot yet."""
    g = np.arange(t0, t1, r_ms, dtype=np.int64)
    k = np.searchsorted(ctx["t"], g, side="right") - 1
    ok = k >= 0
    kk = np.clip(k, 0, None)
    out = {"t": g, "k": k, "age_s": np.where(ok, (g - ctx["t"][kk]) / 1000.0, np.nan)}
    for name in ("mid", "spread_bps", "obi_l1", "micro_bps"):
        out[name] = np.where(ok, s[name][kk], np.nan)
    lv5 = "obi_l5" if "obi_l5" in s else "obi_l1"
    out["obi_l5"] = np.where(ok, s[lv5][kk], np.nan)
    out["log_depth"] = np.where(ok, s[[c for c in s if c.startswith("log_depth_l")][-1]][kk], np.nan)
    lm = np.log(out["mid"])
    out["ret_bps"] = np.r_[np.nan, np.diff(lm)] * 1e4
    return out


def build_day(day: str, cfg: C.DatasetConfig, log=print):
    """Features, forward label inputs, and sequence base grid for decision times inside UTC day `day`.

    Returns (features: pl.DataFrame, fwd: pl.DataFrame, seq: pl.DataFrame, info: dict) or None if no data.
    """
    ctx = load_context(day, cfg, log=log)
    if not ctx or len(ctx["t"]) < 2:
        return None
    t0 = _day_start_ms(day)
    t1 = t0 + DAY_MS
    q = cfg.quality
    s = snapshot_quantities(ctx)
    st = ctx["t"]
    # ---------------- decision times
    if cfg.sampling == "grid":
        T = np.arange(t0, t1, cfg.sample_step_s * 1000, dtype=np.int64)
    else:
        T = st[(st >= t0) & (st < t1)]
    k = np.searchsorted(st, T, side="right") - 1
    keep = k >= 0
    T, k = T[keep], k[keep]
    if len(T) == 0:
        return None
    age = (T - st[k]) / 1000.0
    # time since the most recent snapshot gap > history_gap_s (or since the first loaded snapshot)
    gaps = np.r_[np.inf, np.diff(st)]
    big = np.flatnonzero(gaps > q.history_gap_s * 1000)
    last_big = big[np.searchsorted(big, k, side="right") - 1]
    since_gap = (T - st[last_big]) / 1000.0
    f: dict[str, np.ndarray] = {"t": T}
    meta: dict[str, int] = {}

    def add(name, arr, window=0):
        f[name] = np.asarray(arr, float)
        meta[name] = int(window)

    groups = set(cfg.feature_groups)
    windows = C.windows_for(cfg.lookback_s)
    if "book" in groups:
        add("spread_bps", s["spread_bps"][k])
        add("spread_abs", s["spread"][k])
        add("micro_bps", s["micro_bps"][k])
        add("book_age_s", age)
        add("feed_lag_s", (ctx["t_rx"][k] - ctx["t_ex"][k]) / 1000.0)
        add("locked", ctx["locked"][k].astype(float))
    if "depth" in groups:
        for c in s:
            if c.startswith(("obi_", "depth_ratio_", "log_depth_", "bid_depth_", "ask_depth_")) or c in (
                    "bid_width_bps", "ask_width_bps", "slope_ratio"):
                add(c, s[c][k])
    cum_t = st
    if "returns" in groups or "rise" in groups or "intensity" in groups or "quote_ofi" in groups or "depth" in groups:
        lmid = np.log(s["mid"])
        r = cfg.seq_resolution_s * 1000
        G = base_grid(ctx, s, t0 - (cfg.lookback_s + 60) * 1000 - (t0 % r), t1, r)
        gi = np.searchsorted(G["t"], T, side="right") - 1  # last base point <= T
        r2 = np.nan_to_num(G["ret_bps"] ** 2)
        cr2 = np.r_[0, np.cumsum(r2)]
        for w in windows:
            wm = w * 1000
            kb = np.searchsorted(st, T - wm, side="right") - 1        # book as of T - w
            has = kb >= 0
            kbc = np.clip(kb, 0, None)
            if "returns" in groups:
                add(f"ret_bps_w{w}", np.where(has, (lmid[k] - lmid[kbc]) * 1e4, np.nan), w)
                nstep = max(int(wm // r), 1)
                lo = np.clip(gi - nstep, 0, None)
                add(f"rv_bps_w{w}", np.sqrt((cr2[gi + 1] - cr2[lo + 1]) * (3600_000 / wm)), w)  # per sqrt(hour)
            if "rise" in groups:
                add(f"rise_ask_bps_w{w}", np.where(has, (s["ask"][k] - s["ask"][kbc]) / s["ask"][kbc] * 1e4, np.nan), w)
            if "intensity" in groups:
                add(f"n_snap_w{w}", _window_sum(cum_t, np.r_[0, np.arange(1, len(st) + 1)], T, wm), w)
                add(f"n_l1chg_w{w}", _window_sum(cum_t, np.r_[0, np.cumsum(s["l1_change"])], T, wm), w)
            if "quote_ofi" in groups:
                depth1 = np.r_[0, np.cumsum(s["bq0"] + s["aq0"])]
                cnt = _window_sum(cum_t, np.r_[0, np.arange(1, len(st) + 1)], T, wm)
                avgd = _window_sum(cum_t, depth1, T, wm) / np.maximum(cnt, 1)
                add(f"qofi_w{w}", _window_sum(cum_t, np.r_[0, np.cumsum(s["ofi_e"])], T, wm) / np.maximum(avgd, 1e-9), w)
            if "depth" in groups and w >= 30:
                nstep = max(int(wm // r), 1)
                for nm in ("obi_l1", "obi_l5", "spread_bps"):
                    x = np.nan_to_num(G[nm])
                    cx, cxx = np.r_[0, np.cumsum(x)], np.r_[0, np.cumsum(x * x)]
                    lo = np.clip(gi - nstep, -1, None)
                    n = gi - lo
                    mu = (cx[gi + 1] - cx[lo + 1]) / n
                    add(f"{nm}_mean_w{w}", mu, w)
                    add(f"{nm}_std_w{w}", np.sqrt(np.maximum((cxx[gi + 1] - cxx[lo + 1]) / n - mu ** 2, 0)), w)
    if "deep_book" in groups:
        _deep_book_features(ctx, st, T, k, windows, add)
    if "trades" in groups:
        tt = ctx["tr_t"]
        tq, sg, px = ctx["tr_q"], ctx["tr_s"], ctx["tr_p"]
        cs = lambda x: np.r_[0, np.cumsum(x)]
        c_sq, c_q, c_n, c_pq = cs(sg * tq), cs(tq), cs(np.ones(len(tt))), cs(px * tq)
        c_bq, c_nb, c_lq = cs(np.where(sg > 0, tq, 0.0)), cs((sg > 0).astype(float)), cs(np.log1p(tq))
        mid_k = s["mid"][k]
        kt = np.searchsorted(tt, T, side="right") - 1
        ktc = np.clip(kt, 0, None)
        add("tr_since_last_s", np.where(kt >= 0, (T - tt[ktc]) / 1000.0, np.nan) if len(tt) else np.full(len(T), np.nan))
        add("tr_last_gap_bps", np.where(kt >= 0, (px[ktc] - mid_k) / mid_k * 1e4, np.nan) if len(tt) else np.full(len(T), np.nan))
        for w in windows:
            wm = w * 1000
            vol = _window_sum(tt, c_q, T, wm)
            sv = _window_sum(tt, c_sq, T, wm)
            n = _window_sum(tt, c_n, T, wm)
            bv = _window_sum(tt, c_bq, T, wm)
            nb = _window_sum(tt, c_nb, T, wm)
            add(f"tr_signed_vol_w{w}", sv, w)
            add(f"tr_log_vol_w{w}", np.log1p(vol), w)
            add(f"tr_log_buy_vol_w{w}", np.log1p(bv), w)
            add(f"tr_log_sell_vol_w{w}", np.log1p(np.maximum(vol - bv, 0)), w)
            add(f"tr_count_w{w}", n, w)
            with np.errstate(invalid="ignore", divide="ignore"):
                add(f"tr_imbalance_w{w}", np.where(vol > 0, sv / vol, 0.0), w)
                add(f"tr_count_imb_w{w}", np.where(n > 0, (2 * nb - n) / n, 0.0), w)
                add(f"tr_avg_log_size_w{w}", np.where(n > 0, _window_sum(tt, c_lq, T, wm) / n, 0.0), w)
                vwap = _window_sum(tt, c_pq, T, wm) / vol
                add(f"tr_vwap_gap_bps_w{w}", np.where(vol > 0, (vwap - mid_k) / mid_k * 1e4, 0.0), w)
                if len(tt):
                    kw = np.searchsorted(tt, T - wm, side="right") - 1
                    add(f"tr_ret_bps_w{w}", np.where((kt >= 0) & (kw >= 0), (px[ktc] / px[np.clip(kw, 0, None)] - 1) * 1e4, np.nan), w)
    if "mark" in groups:
        mt = ctx["mk_t"]
        STALE_CTX = 120_000   # mark/oracle older than 2 min -> NaN (imputed by the train-fitted imputer)
        fund = _asof_val(mt, ctx["mk_fund"], T, STALE_CTX)
        mark = _asof_val(mt, ctx["mk_mark"], T, STALE_CTX)
        idx = _asof_val(mt, ctx["mk_index"], T, STALE_CTX)
        with np.errstate(invalid="ignore", divide="ignore"):
            add("funding_rate_bps", fund * 1e4)
            add("basis_bps", (mark - idx) / idx * 1e4)
            add("mid_vs_index_bps", (s["mid"][k] - idx) / idx * 1e4)
            add("mark_age_s", _age_s(mt, T))
            for w in windows:
                if w < 60:      # mark/oracle update every ~5-15 s; shorter windows are mostly zero
                    continue
                wm = w * 1000
                fw = _asof_val(mt, ctx["mk_fund"], T - wm, STALE_CTX)
                mw = _asof_val(mt, ctx["mk_mark"], T - wm, STALE_CTX)
                iw = _asof_val(mt, ctx["mk_index"], T - wm, STALE_CTX)
                add(f"funding_chg_bps_w{w}", (fund - fw) * 1e4, w)
                add(f"basis_chg_bps_w{w}", (mark - idx) / idx * 1e4 - (mw - iw) / iw * 1e4, w)
                add(f"index_ret_bps_w{w}", (idx / iw - 1) * 1e4, w)
                add(f"mark_ret_bps_w{w}", (mark / mw - 1) * 1e4, w)
    if "oi" in groups:
        ot, ov = ctx["oi_t"], ctx["oi_v"]
        oi_now = _asof_val(ot, ov, T, 120_000)
        add("oi_age_s", _age_s(ot, T))
        lmid = np.log(s["mid"])
        c1, c2 = np.r_[0, np.cumsum(ov)], np.r_[0, np.cumsum(ov * ov)]
        for w in windows:
            if w < 60:
                continue
            wm = w * 1000
            with np.errstate(invalid="ignore", divide="ignore"):
                oi_w = _asof_val(ot, ov, T - wm, 120_000)
                chg = np.log(oi_now / oi_w) * 1e4                      # OI change in bps
                add(f"oi_chg_bps_w{w}", chg, w)
                kb = np.searchsorted(st, T - wm, side="right") - 1
                dp = np.where(kb >= 0, (lmid[k] - lmid[np.clip(kb, 0, None)]) * 1e4, np.nan)
                # OI change signed by the price move: + = OI and price move together (e.g. new longs up / covering
                # down is -); - = new shorts on a falling price or short covering on a rally. Capped at 50 bps.
                add(f"oi_x_ret_w{w}", np.sign(chg) * np.sign(dp) * np.minimum(np.abs(chg), 50), w)
                lo = np.searchsorted(ot, T - wm, side="right")
                hi = np.searchsorted(ot, T, side="right")
                n = hi - lo
                mu = (c1[hi] - c1[lo]) / n
                sd = np.sqrt(np.maximum((c2[hi] - c2[lo]) / n - mu ** 2, 0))
                add(f"oi_z_w{w}", np.where((n >= 3) & (sd > 0), (oi_now - mu) / sd, 0.0), w)
    if "orderflow" in groups:
        _orderflow_features(ctx, cfg, T, t0, windows, add)
    if "time" in groups:
        ts = pd.to_datetime(T, unit="ms", utc=True)
        hour = ts.hour + ts.minute / 60
        add("hour_sin", np.sin(2 * np.pi * hour / 24))
        add("hour_cos", np.cos(2 * np.pi * hour / 24))
        add("weekday", ts.weekday)
        add("us_session", ((ts.weekday < 5) & (hour >= US_OPEN_H) & (hour < US_CLOSE_H)).astype(float))
    feats = pl.DataFrame(f).with_columns(
        pl.Series("bid", s["bid"][k]), pl.Series("ask", s["ask"][k]),
        pl.Series("since_gap_s", since_gap), pl.Series("valid_now", age <= q.stale_s))
    # ---------------- forward label inputs (separate file; never features)
    fwd = {"t": T}
    for H in cfg.horizons_s:
        rr = forward_min_ask(st, s["ask"], T, H * 1000, q.max_gap_s * 1000, snap_bid=s["bid"])
        # the window must also start from a fresh book
        rr["valid"] &= age <= q.stale_s
        fwd[f"fwd_min_ask_{H}"] = rr["min_ask"]
        fwd[f"fwd_end_ask_{H}"] = rr["end_ask"]
        fwd[f"fwd_max_bid_{H}"] = rr["max_bid"]
        fwd[f"fwd_valid_{H}"] = rr["valid"]
        fwd[f"fwd_reason_{H}"] = np.where(age > q.stale_s, 5, rr["reason"]).astype(np.int8)
    fwd = pl.DataFrame(fwd)
    # ---------------- sequence base grid for the day (plus look-back context)
    r = cfg.seq_resolution_s * 1000
    G = base_grid(ctx, s, t0 - (C.LOOKBACK_S_OPTIONS[-1] + 60) * 1000 - (t0 % r), t1, r)
    kq = np.clip(G["k"], 0, None)
    tt = ctx["tr_t"]
    gsv = _window_sum(tt, np.r_[0, np.cumsum(ctx["tr_s"] * ctx["tr_q"])], G["t"], r)
    gn = _window_sum(tt, np.r_[0, np.arange(1, len(tt) + 1)], G["t"], r)
    gofi = _window_sum(st, np.r_[0, np.cumsum(s["ofi_e"])], G["t"], r)
    with np.errstate(invalid="ignore", divide="ignore"):
        gidx = _asof_val(ctx["mk_t"], ctx["mk_index"], G["t"], 120_000)
        gbasis = (G["mid"] - gidx) / gidx * 1e4
        goi = _asof_val(ctx["oi_t"], ctx["oi_v"], G["t"], 120_000)
        goi_chg = np.r_[np.nan, np.diff(np.log(goi))] * 1e4
    seq = pl.DataFrame({
        "t": G["t"], "mid_vs_index_bps": gbasis, "oi_chg_bps": goi_chg, "ret_bps": G["ret_bps"], "spread_bps": G["spread_bps"], "micro_bps": G["micro_bps"],
        "obi_l1": G["obi_l1"], "obi_l5": G["obi_l5"], "log_depth": G["log_depth"],
        "qofi": gofi / np.maximum(s["bq0"][kq] + s["aq0"][kq], 1e-9), "tr_signed_vol": gsv, "tr_count": gn.astype(float),
        "age_s": G["age_s"], "mask": (G["age_s"] <= q.stale_s) & (G["k"] >= 0)})
    info = {"day": day, "decisions": len(T), "valid_now": int((age <= q.stale_s).sum()),
            "quality": ctx["quality"], "feature_windows": meta}
    return feats, fwd, seq, info
