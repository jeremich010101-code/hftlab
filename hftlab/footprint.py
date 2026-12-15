"""Footprint chart from the recorded trades + L2 order-book snapshots (self-contained HTML/SVG, no dependencies).

What is drawn (one column per bar, one row per price bin):
  cell text      "bid x ask": volume traded by sell aggressors (hit the bid) x by buy aggressors (lifted the ask)
                 at that price in the bar. Aggressor side = trade feed flag (is_buyer_maker), not inferred.
  cell fill      delta (ask - bid) of the cell, diverging blue (buy) <-> red (sell), gray = balanced.
  bold + edge    diagonal imbalance: ask[p] >= ratio x bid[p - 1] (buy, blue edge) or bid[p] >= ratio x ask[p + 1]
                 (sell, red edge). Same rule as the of_fp_* features (orderflow.py).
  outlined row   the bar's POC (most traded price).
  side strips    resting L2 depth at that price in the last book snapshot at or before the bar close
                 (bid quantity on the left edge, ask on the right edge; width ~ quantity / max shown). MBP data:
                 aggregated per price level (with order counts), not individual orders (MBO).
  right panel    volume profile of the whole range: POC, value area (70 %), HVN / LVN (same rules as orderflow.py).
  lower panels   delta per bar, and cumulative delta (from the start of the range) with price/CVD divergence marks
                 (bar makes a new high of the last `div_bars` bars while CVD does not = bearish; mirrored for lows).

Usage:
  .venv/Scripts/python -m hftlab.footprint --inst SOL --start 2026-09-15T14:00 --end 2026-09-15T16:00 --bar 300
  options: --bin <price units> (default auto), --ratio 3, --out results/footprint/<name>.html
"""
from __future__ import annotations

import argparse
import html
import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import polars as pl

from . import config as C
from . import market as M
from . import orderflow as OF

BUY, SELL, MID = (42, 120, 214), (227, 73, 72), (240, 239, 236)   # palette blue / red, neutral gray midpoint
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
AQUA, VIOLET = "#1baf7a", "#6250d6"


def _ms(s: str) -> int:
    ts = pd.Timestamp(s)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    return int(ts.value // 10**6)


def _days(t0: int, t1: int) -> list[str]:
    d = datetime.fromtimestamp(t0 / 1000, timezone.utc).date()
    out = []
    while datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp() * 1000 < t1:
        out.append(d.strftime("%Y-%m-%d"))
        d += timedelta(days=1)
    return out


def load_range(inst: str, t0: int, t1: int, clock: str = "received") -> tuple[pl.DataFrame, pl.DataFrame]:
    """Cleaned trades (t, price, qty, sign) and valid book snapshots (t, bp*, bq*, ap*, aq*) in [t0, t1)."""
    tc = "t_rx" if clock == "received" else "t_ex"
    avail = set(M.raw_days(inst=inst))
    trs, bks = [], []
    for d in _days(t0, t1):
        if d not in avail:
            continue
        M.ensure_clean_day(d, log=lambda *_: None, inst=inst)
        trs.append(M.load_day(d, "trades", inst))
        bks.append(M.load_day(d, "book", inst))
    if not trs:
        raise ValueError(f"no data for {inst} in the requested range")
    tr = pl.concat(trs, how="vertical_relaxed").rename({tc: "t"}).filter((pl.col("t") >= t0) & (pl.col("t") < t1)).sort("t")
    bk = pl.concat(bks, how="vertical_relaxed").filter(~(pl.col("bad") | pl.col("crossed"))).rename({tc: "t"})
    bk = bk.filter((pl.col("t") >= t0 - 60_000) & (pl.col("t") < t1)).sort("t")
    return tr.select("t", "price", "qty", "sign"), bk


def auto_bin(price: np.ndarray, bar_id: np.ndarray, tick: float) -> float:
    """Price-row size: a 'nice' multiple of the tick giving ~8 rows for the median bar range and <= 90 rows overall."""
    rng = pd.Series(price).groupby(bar_id).agg(lambda x: x.max() - x.min()).median()
    target = max(rng / 8, (price.max() - price.min()) / 90, tick)
    mag = 10 ** math.floor(math.log10(target))
    for m in (1, 2, 2.5, 5, 10):
        if m * mag >= target:
            return max(round(m * mag / tick) * tick, tick)
    return target


def build(inst: str, start: str, end: str, bar_s: int = 300, bin_size: float | None = None, ratio: float = 3.0,
          clock: str = "received") -> dict:
    t0, t1 = _ms(start), _ms(end)
    tr, bk = load_range(inst, t0, t1, clock)
    if tr.height == 0:
        raise ValueError("no trades in range")
    t, px, q, sg = (tr[c].to_numpy() for c in ("t", "price", "qty", "sign"))
    sg = sg.astype(float)
    bar = (t - t0) // (bar_s * 1000)
    nbar = int((t1 - t0 + bar_s * 1000 - 1) // (bar_s * 1000))
    tick = float(np.min(np.diff(np.unique(np.round(px, 8))))) if len(np.unique(px)) > 1 else 1.0
    bs = bin_size or auto_bin(px, bar, tick)
    row = np.floor(px / bs + 1e-9).astype(np.int64)
    r0, r1 = int(row.min()), int(row.max())
    nr = r1 - r0 + 1
    ri = row - r0
    bid = np.zeros((nbar, nr))
    ask = np.zeros((nbar, nr))
    np.add.at(ask, (bar[sg > 0], ri[sg > 0]), q[sg > 0])
    np.add.at(bid, (bar[sg < 0], ri[sg < 0]), q[sg < 0])
    # OHLC per bar (trade prices)
    df = pd.DataFrame({"bar": bar, "px": px})
    g = df.groupby("bar")["px"]
    ohlc = pd.DataFrame({"o": g.first(), "h": g.max(), "l": g.min(), "c": g.last()}).reindex(range(nbar))
    delta = (ask - bid).sum(1)
    vol = (ask + bid).sum(1)
    cvd = np.cumsum(delta)
    # resting L2 depth at each bar close, per price row
    L = sum(1 for c in bk.columns if c.startswith("bp"))
    bt = bk["t"].to_numpy()
    BP, BQ = bk.select([f"bp{i}" for i in range(L)]).to_numpy(), np.nan_to_num(bk.select([f"bq{i}" for i in range(L)]).to_numpy())
    AP, AQ = bk.select([f"ap{i}" for i in range(L)]).to_numpy(), np.nan_to_num(bk.select([f"aq{i}" for i in range(L)]).to_numpy())
    rest_b = np.zeros((nbar, nr))
    rest_a = np.zeros((nbar, nr))
    snap_age = np.full(nbar, np.nan)
    for b in range(nbar):
        te = t0 + (b + 1) * bar_s * 1000 - 1
        k = np.searchsorted(bt, te, side="right") - 1
        if k < 0:
            continue
        snap_age[b] = (te - bt[k]) / 1000
        for P, Q, R in ((BP[k], BQ[k], rest_b), (AP[k], AQ[k], rest_a)):
            ok = np.isfinite(P)
            rr = np.floor(P[ok] / bs + 1e-9).astype(np.int64) - r0
            inr = (rr >= 0) & (rr < nr)
            np.add.at(R[b], rr[inr], Q[ok][inr])
    # aggressor flag vs quote rule on the as-of book (data-quality check; the as-of book can be seconds old)
    kb = np.searchsorted(bt, t, side="right") - 1
    okb = kb >= 0
    kbc = np.clip(kb, 0, None)
    at_ask, at_bid = px >= AP[kbc, 0], px <= BP[kbc, 0]
    decided = okb & (at_ask ^ at_bid)
    agree = float(np.mean(np.where(at_ask, 1, -1)[decided] == sg[decided])) if decided.any() else float("nan")
    # range profile: POC / VA / HVN / LVN with the same rules as the features
    prof = (ask + bid).sum(0)
    p = C.orderflow_params(inst)
    out = np.empty(11)
    OF.profile_stats(prof.astype(float), 0, nr - 1, 0.0, p["va_frac"], p["hvn_k"], p["lvn_k"], out)
    poc = int(np.argmax(prof))
    a, b_, _ = OF._value_area(prof.astype(float), 0, nr - 1, poc, p["va_frac"])
    hvn, lvn = nodes(prof, p["hvn_k"], p["lvn_k"])
    return {"inst": inst, "t0": t0, "t1": t1, "bar_s": bar_s, "bin": bs, "tick": tick, "r0": r0, "nr": nr, "nbar": nbar,
            "bid": bid, "ask": ask, "ohlc": ohlc, "delta": delta, "vol": vol, "cvd": cvd, "rest_b": rest_b, "rest_a": rest_a,
            "snap_age": snap_age, "ratio": ratio, "agree": agree, "n_trades": len(t), "profile": prof, "poc": poc,
            "va": (a, b_), "hvn": hvn, "lvn": lvn, "book_levels": L, "va_frac": p["va_frac"]}


def nodes(prof: np.ndarray, hvn_k: float, lvn_k: float) -> tuple[list[int], list[int]]:
    """HVN / LVN rows of a profile (same rule as orderflow.profile_stats)."""
    nz = np.flatnonzero(prof > 0)
    if len(nz) == 0:
        return [], []
    lo, hi = nz[0], nz[-1]
    h = prof[lo:hi + 1].astype(float)
    sm = np.convolve(np.r_[0, h, 0], [0.25, 0.5, 0.25], "valid")
    mean = h.mean()
    hv, lv = [], []
    for i in range(len(sm)):
        left = sm[i - 1] if i > 0 else -1
        right = sm[i + 1] if i < len(sm) - 1 else -1
        if sm[i] >= hvn_k * mean and sm[i] >= left and sm[i] > right:
            hv.append(lo + i)
        if 0 < i < len(sm) - 1 and sm[i] <= lvn_k * mean and sm[i] <= left and sm[i] < right:
            lv.append(lo + i)
    return hv, lv


def divergences(ohlc: pd.DataFrame, cvd: np.ndarray, n: int) -> list[tuple[int, str]]:
    """Bars whose high (low) is the highest (lowest) of the last n bars while CVD is not at its n-bar high (low)."""
    out = []
    h, l = ohlc["h"].to_numpy(), ohlc["l"].to_numpy()
    for i in range(1, len(cvd)):
        j = max(0, i - n + 1)
        if not np.isfinite(h[i]):
            continue
        if h[i] >= np.nanmax(h[j:i + 1]) and np.nanmax(h[j:i]) < h[i] and cvd[i] < np.max(cvd[j:i]):
            out.append((i, "bear"))
        elif l[i] <= np.nanmin(l[j:i + 1]) and np.nanmin(l[j:i]) > l[i] and cvd[i] > np.min(cvd[j:i]):
            out.append((i, "bull"))
    return out


def _mix(c, t):
    return "#%02x%02x%02x" % tuple(int(round(MID[i] + (c[i] - MID[i]) * t)) for i in range(3))


def _fq(v):
    if v <= 0:
        return "0"
    if v >= 1e6:
        return f"{v / 1e6:.1f}M"
    if v >= 1e4:
        return f"{v / 1e3:.0f}k"
    if v >= 100:
        return f"{v:.0f}"
    if v >= 10:
        return f"{v:.1f}"
    return f"{v:.2f}".rstrip("0").rstrip(".") if v >= 0.01 else f"{v:.0e}"


def _fs(v):
    """Signed compact number for panel labels (e.g. +3.6k, -232k)."""
    return ("+" if v > 0 else "-" if v < 0 else "") + _fq(abs(v))


def _pfmt(p, bs):
    dec = max(0, -int(math.floor(math.log10(bs))) + (1 if round(bs / 10 ** math.floor(math.log10(bs)), 6) == 2.5 else 0))
    return f"{p:.{dec}f}"


def render(fp: dict, div_bars: int = 6) -> str:
    nb, nr, bs, r0 = fp["nbar"], fp["nr"], fp["bin"], fp["r0"]
    bid, ask = fp["bid"], fp["ask"]
    rows = np.flatnonzero((bid + ask).sum(0) > 0)
    lo_r, hi_r = int(rows.min()), int(rows.max())
    lo_r, hi_r = max(lo_r - 1, 0), min(hi_r + 1, nr - 1)
    R = hi_r - lo_r + 1
    CW, RH, ML, MT, PW = 104, 15, 70, 40, 150
    W = ML + nb * CW + 20 + PW + 44
    HF = MT + R * RH
    H_D, H_C = 90, 120
    H = HF + 30 + H_D + 24 + H_C + 46
    y_of = lambda r: MT + (hi_r - r) * RH
    cell_tot = np.abs(ask - bid)
    dmax = np.percentile(cell_tot[cell_tot > 0], 98) if (cell_tot > 0).any() else 1
    rmax = max(np.percentile(np.r_[fp["rest_b"][fp["rest_b"] > 0], fp["rest_a"][fp["rest_a"] > 0], 1e-9], 98), 1e-9)
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="ui-monospace,Consolas,monospace" font-size="10.5">',
         f'<rect width="{W}" height="{H}" fill="{SURF}"/>']
    # price axis + grid
    step = max(1, R // 30)
    for r in range(lo_r, hi_r + 1):
        y = y_of(r)
        if (r - lo_r) % step == 0:
            o.append(f'<text x="{ML - 6}" y="{y + RH - 4}" text-anchor="end" fill="{INK2}">{_pfmt((r0 + r) * bs, bs)}</text>')
        o.append(f'<line x1="{ML}" x2="{ML + nb * CW}" y1="{y + RH}" y2="{y + RH}" stroke="{GRID}" stroke-width="0.5"/>')
    ratio = fp["ratio"]
    for b in range(nb):
        x = ML + b * CW
        tot = bid[b] + ask[b]
        if tot.sum() == 0:
            continue
        pr = int(np.argmax(tot))
        nzr = np.flatnonzero(tot > 0)
        bl, bh = nzr.min(), nzr.max()
        for r in range(bl, bh + 1):
            if not (lo_r <= r <= hi_r):
                continue
            y = y_of(r)
            d = ask[b, r] - bid[b, r]
            t = min(abs(d) / dmax, 1.0) * 0.85
            fill = _mix(BUY if d > 0 else SELL, t) if tot[r] > 0 else SURF
            o.append(f'<rect x="{x + 6}" y="{y + 1}" width="{CW - 12}" height="{RH - 2}" rx="2" fill="{fill}"/>')
            ib = r > bl and ask[b, r] > 0 and ask[b, r] >= ratio * bid[b, r - 1]
            is_ = r < bh and bid[b, r] > 0 and bid[b, r] >= ratio * ask[b, r + 1]
            if ib or is_:
                col = "#%02x%02x%02x" % (BUY if ib else SELL)
                o.append(f'<rect x="{x + 6.75}" y="{y + 1.75}" width="{CW - 13.5}" height="{RH - 3.5}" rx="2" fill="none" stroke="{col}" stroke-width="1.5"/>')
            if r == pr:
                o.append(f'<rect x="{x + 4}" y="{y}" width="{CW - 8}" height="{RH}" rx="2" fill="none" stroke="{INK}" stroke-width="1.2"/>')
            wt = ' font-weight="700"' if (ib or is_) else ""
            o.append(f'<text x="{x + CW / 2 - 4}" y="{y + RH - 4}" text-anchor="end" fill="{INK}"{" font-weight=\"700\"" if is_ else ""}>{_fq(bid[b, r])}</text>'
                     f'<text x="{x + CW / 2}" y="{y + RH - 4}" text-anchor="middle" fill="{MUTED}">x</text>'
                     f'<text x="{x + CW / 2 + 4}" y="{y + RH - 4}" fill="{INK}"{" font-weight=\"700\"" if ib else ""}>{_fq(ask[b, r])}</text>')
            o.append(f'<rect x="{x}" y="{y}" width="{CW}" height="{RH}" fill="transparent"><title>{_pfmt((r0 + r) * bs, bs)}  bar {b + 1}\n'
                     f'bid (sell aggr) {bid[b, r]:.4g} x ask (buy aggr) {ask[b, r]:.4g}\ndelta {d:+.4g}'
                     f'{"  BUY IMBALANCE" if ib else ""}{"  SELL IMBALANCE" if is_ else ""}{"  bar POC" if r == pr else ""}\n'
                     f'resting at bar close: bid {fp["rest_b"][b, r]:.4g} / ask {fp["rest_a"][b, r]:.4g}</title></rect>')
        # resting depth strips over the whole visible range (book at bar close)
        for r in range(lo_r, hi_r + 1):
            y = y_of(r)
            for qv, side in ((fp["rest_b"][b, r], 0), (fp["rest_a"][b, r], 1)):
                if qv > 0:
                    w = 1 + 4 * min(qv / rmax, 1.0)
                    xx = x + 1 if side == 0 else x + CW - 1 - w
                    col = "#%02x%02x%02x" % (BUY if side == 0 else SELL)
                    o.append(f'<rect x="{xx:.1f}" y="{y + 2}" width="{w:.1f}" height="{RH - 4}" fill="{col}" opacity="0.55"/>')
        # OHLC tick marks (open left, close right) - thin
        oh = fp["ohlc"].iloc[b]
        if np.isfinite(oh["o"]):
            yo = y_of(int(np.floor(oh["o"] / bs + 1e-9)) - r0) + RH / 2
            yc = y_of(int(np.floor(oh["c"] / bs + 1e-9)) - r0) + RH / 2
            o.append(f'<line x1="{x + 2}" x2="{x + 6}" y1="{yo}" y2="{yo}" stroke="{INK}" stroke-width="2"/>'
                     f'<line x1="{x + CW - 6}" x2="{x + CW - 2}" y1="{yc}" y2="{yc}" stroke="{INK}" stroke-width="2"/>')
        tl = pd.to_datetime(fp["t0"] + b * fp["bar_s"] * 1000, unit="ms", utc=True).strftime("%H:%M")
        o.append(f'<text x="{x + CW / 2}" y="{MT - 8}" text-anchor="middle" fill="{INK2}">{tl}</text>')
    # range profile panel
    px0 = ML + nb * CW + 20
    prof = fp["profile"]
    pm = prof.max() or 1
    va_lo, va_hi = fp["va"]
    o.append(f'<text x="{px0}" y="{MT - 8}" fill="{INK2}">profile (range)</text>')
    for r in range(lo_r, hi_r + 1):
        y = y_of(r)
        w = PW * prof[r] / pm
        col = "#2a78d6" if va_lo <= r <= va_hi else "#b7d3f6"
        if w > 0:
            o.append(f'<rect x="{px0}" y="{y + 1}" width="{max(w, 1):.1f}" height="{RH - 2}" rx="2" fill="{col}">'
                     f'<title>{_pfmt((r0 + r) * bs, bs)}  volume {prof[r]:.4g}{"  (value area)" if va_lo <= r <= va_hi else ""}</title></rect>')
    for r, lab, col in [(fp["poc"], "POC", INK)] + [(r, "HVN", AQUA) for r in fp["hvn"]] + [(r, "LVN", VIOLET) for r in fp["lvn"]]:
        if lo_r <= r <= hi_r:
            y = y_of(r) + RH / 2
            o.append(f'<line x1="{ML}" x2="{px0 + PW}" y1="{y}" y2="{y}" stroke="{col}" stroke-width="{1.5 if lab == "POC" else 1}" '
                     f'stroke-dasharray="{"" if lab == "POC" else "4 3"}" opacity="{0.9 if lab == "POC" else 0.6}"/>')
            o.append(f'<text x="{px0 + PW + 4}" y="{y + 3.5}" fill="{INK2}">{lab}</text>')
    for r, lab in ((va_hi, "VAH"), (va_lo, "VAL")):
        y = y_of(r) + (0 if lab == "VAH" else RH)
        o.append(f'<line x1="{px0}" x2="{px0 + PW}" y1="{y}" y2="{y}" stroke="{INK2}" stroke-width="1"/>'
                 f'<text x="{px0 + PW + 4}" y="{y + 3.5}" fill="{INK2}">{lab}</text>')
    # delta panel
    y0 = HF + 30
    dl = fp["delta"]
    dm = np.max(np.abs(dl)) or 1
    o.append(f'<text x="{ML}" y="{y0 - 6}" fill="{INK2}">delta per bar (buy - sell aggressor volume)</text>')
    zy = y0 + H_D / 2
    o.append(f'<line x1="{ML}" x2="{ML + nb * CW}" y1="{zy}" y2="{zy}" stroke="{MUTED}" stroke-width="0.8"/>')
    for b in range(nb):
        h_ = (H_D / 2 - 4) * abs(dl[b]) / dm
        col = "#%02x%02x%02x" % (BUY if dl[b] > 0 else SELL)
        y = zy - h_ if dl[b] > 0 else zy
        o.append(f'<rect x="{ML + b * CW + 20}" y="{y:.1f}" width="{CW - 40}" height="{max(h_, 0.5):.1f}" rx="2" fill="{col}">'
                 f'<title>bar {b + 1}: delta {dl[b]:+.4g}, volume {fp["vol"][b]:.4g}</title></rect>')
        o.append(f'<text x="{ML + b * CW + CW / 2}" y="{(y - 3) if dl[b] > 0 else (y + h_ + 11):.1f}" text-anchor="middle" fill="{INK2}">{_fs(dl[b])}</text>')
    o.append(f'<text x="{ML - 6}" y="{zy + 3}" text-anchor="end" fill="{INK2}">0</text>')
    # CVD panel
    y1 = y0 + H_D + 24
    cv = fp["cvd"]
    lo_c, hi_c = min(cv.min(), 0), max(cv.max(), 0)
    sp = (hi_c - lo_c) or 1
    yc = lambda v: y1 + 8 + (H_C - 16) * (hi_c - v) / sp
    o.append(f'<text x="{ML}" y="{y1 - 6}" fill="{INK2}">cumulative delta (from range start)  ▲ bullish / ▼ bearish price-CVD divergence ({div_bars}-bar)</text>')
    o.append(f'<line x1="{ML}" x2="{ML + nb * CW}" y1="{yc(0):.1f}" y2="{yc(0):.1f}" stroke="{MUTED}" stroke-width="0.8"/>')
    for v in (lo_c, hi_c):
        o.append(f'<text x="{ML - 6}" y="{yc(v) + 3:.1f}" text-anchor="end" fill="{INK2}">{_fs(v)}</text>')
    pts = " ".join(f"{ML + b * CW + CW / 2:.1f},{yc(cv[b]):.1f}" for b in range(nb))
    o.append(f'<polyline points="{pts}" fill="none" stroke="#2a78d6" stroke-width="2"/>')
    for b in range(nb):
        o.append(f'<circle cx="{ML + b * CW + CW / 2:.1f}" cy="{yc(cv[b]):.1f}" r="4" fill="#2a78d6" stroke="{SURF}" stroke-width="2">'
                 f'<title>bar {b + 1}: CVD {cv[b]:+.4g}</title></circle>')
    for b, kind in divergences(fp["ohlc"], cv, div_bars):
        x = ML + b * CW + CW / 2
        col = "#%02x%02x%02x" % (SELL if kind == "bear" else BUY)
        y = yc(cv[b]) - 12 if kind == "bear" else yc(cv[b]) + 16
        o.append(f'<text x="{x}" y="{y:.1f}" text-anchor="middle" fill="{col}" font-size="12">{"▼" if kind == "bear" else "▲"}'
                 f'<title>{kind}ish divergence: price new {"high" if kind == "bear" else "low"} of {div_bars} bars, CVD not confirming</title></text>')
    o.append("</svg>")
    t0s = pd.to_datetime(fp["t0"], unit="ms", utc=True).strftime("%Y-%m-%d %H:%M")
    t1s = pd.to_datetime(fp["t1"], unit="ms", utc=True).strftime("%Y-%m-%d %H:%M")
    age = np.nanmedian(fp["snap_age"])
    head = (f"<h2>{html.escape(fp['inst'])} footprint {t0s} → {t1s} UTC</h2>"
            f"<p>{fp['bar_s'] // 60 if fp['bar_s'] >= 60 else fp['bar_s']}{'-min' if fp['bar_s'] >= 60 else '-s'} bars, price row = "
            f"{_pfmt(fp['bin'], fp['bin'])} ({fp['bin'] / fp['tick']:.0f} ticks), {fp['n_trades']:,} trades, "
            f"diagonal imbalance ratio {fp['ratio']:g}:1, value area {fp['va_frac']:.0%}. "
            f"Cell = <b>bid</b> (sell-aggressor volume) x <b>ask</b> (buy-aggressor volume). Fill = cell delta (blue buy, red sell). "
            f"Blue / red edge + bold = diagonal buy / sell imbalance. Black outline = bar POC. "
            f"Side strips = resting L2 depth at bar close (bid left, ask right; book {fp['book_levels']} levels/side, "
            f"median snapshot age at bar close {age:.1f} s). Hover any cell for values.</p>"
            f"<p class='muted'>Data check: trade-feed aggressor flag agrees with the quote rule on the as-of book for "
            f"{fp['agree']:.1%} of trades printed at the bid or ask (the as-of book can be seconds old, so 100% is not expected). "
            f"Book is market-by-price (aggregated levels + order counts), not market-by-order: queue position, adds, "
            f"modifications and cancels of individual orders are not observable.</p>")
    return ("<!doctype html><html><head><meta charset='utf-8'><title>footprint</title><style>"
            "body{font-family:system-ui,sans-serif;background:#fcfcfb;color:#0b0b0b;margin:16px}"
            "p{max-width:1100px;font-size:13px;color:#52514e}.muted{color:#898781}.wrap{overflow-x:auto}</style></head><body>"
            f"{head}<div class='wrap'>{''.join(o)}</div></body></html>")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inst", default=C.DEFAULT_INSTRUMENT, choices=list(C.INSTRUMENTS))
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--bar", type=int, default=300, help="bar length (s)")
    ap.add_argument("--bin", type=float, default=None, help="price row size in price units (default auto)")
    ap.add_argument("--ratio", type=float, default=3.0, help="diagonal imbalance ratio")
    ap.add_argument("--div-bars", type=int, default=6)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    fp = build(a.inst, a.start, a.end, a.bar, a.bin, a.ratio)
    out = a.out or str(C.ROOT / "results" / "footprint" /
                       f"footprint_{C.inst_suffix(a.inst).strip('_') or 'SP500'}_{a.start.replace(':', '')}_{a.bar}s.html")
    from pathlib import Path
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(render(fp, a.div_bars), encoding="utf-8")
    print(f"wrote {out}  ({fp['nbar']} bars x {fp['nr']} rows, bin {fp['bin']:g}, {fp['n_trades']:,} trades, "
          f"aggressor/quote agreement {fp['agree']:.1%})")


if __name__ == "__main__":
    main()
