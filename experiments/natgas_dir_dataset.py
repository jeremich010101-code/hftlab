"""xyz:NATGAS short-horizon direction dataset: order-book / order-flow features + 3-class barrier label.

Data: data/cryptohftdata/xyz/NATGAS/<type>/<day>.parquet (experiments/download_xyz.py). Raw 20-level book
snapshots every ~5.4 s (exchange clock event_time, received ~0.9 s later), every trade (received ~0.35 s
later), mark/index/funding and open interest every ~15 s. All clocks in int64 ms.

Decision timing (leak-free, see memory stale-book-leak):
  For every book snapshot k the decision is taken at t_k = ex_k - LAT_MS (500 ms before the book k is stamped).
  Features use only data RECEIVED by t_k: the latest book j with rx_j <= t_k (typically snapshot k-1, ~4.9 s old)
  and trades / mark rows with rx <= t_k. The order sent at t_k reaches the exchange around ex_k, so the reference
  price is the mid of book k, which the features have never seen.

Label for horizon H and distance d bps (d = round-trip fee: 1.2 maker+taker, 1.8 taker+taker):
  up = ref * exp(d/1e4), dn = ref * exp(-d/1e4), window (ex_k, ex_k + H]
  rise (2)  the price reaches up before dn       fall (0)  reaches dn before up       time (1)  neither
  "Reaches" = a later book snapshot mid crosses the barrier, OR a trade proves the mid crossed it: a sell-aggressor
  trade prints at the bid, so bid >= up implies mid > up; a buy-aggressor print at the ask <= dn implies mid < dn.
  The trade rule adds sub-second resolution between the 5.4 s snapshots without bid-ask-bounce false touches
  (it only ever under-detects). Both barriers at the same ms -> invalid (rare).
  Invalid: no snapshot after ex_k + H within 30 s, a snapshot gap > 30 s inside the window, or a > 30 s gap before k.
  Also stored: hit time (ms after ex_k), r_exit = log return to the exit (barrier crossing point: snapshot mid, or
  trade price -/+ half the reference spread for trade-detected hits; mid at the last snapshot <= ex_k + H for
  time exits); rend_h<H> = log return from ref to the mid of the last snapshot <= ex_k + H (hold-to-H exit).

Usage: .venv/Scripts/python -u -m experiments.natgas_dir_dataset [--h 15,30,60] [--d 1.2,1.8]
Output: results/natgas_dir/dataset.parquet (+ cache/snap_<day>.parquet per-day book features)
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numba as nb
import numpy as np
import pandas as pd

from hft import xyz

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "cryptohftdata" / "xyz" / "NATGAS"
OUT = ROOT / "results" / "natgas_dir"
CACHE = OUT / "cache"
LAT_MS = 500
GAP_MS = 30_000
TICK = 1e-4
TRADE_W = (1, 3, 5, 10, 15, 30, 60, 120, 300)          # s
BOOK_W = (15, 30, 60, 120, 300)                         # s, mid returns
RV_W = (60, 300, 900)                                   # s, realised vol
OFI_W = (15, 30, 60, 120)                               # s, summed OFI
LARGE_NTL = 2_000.0                                     # $ notional of a "large" trade
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


# ------------------------------------------------------------------------------------------------
# per-day book snapshot features (cached)
# ------------------------------------------------------------------------------------------------
def _ofi(bp, bq, ap, aq, levels):
    """Cont-style order-flow imbalance between consecutive snapshots, summed over the first `levels` levels."""
    e = np.zeros(len(bp))
    for L in range(levels):
        pb, qb, pa, qa = bp[:, L], bq[:, L], ap[:, L], aq[:, L]
        eb = np.where(pb[1:] >= pb[:-1], qb[1:], 0) - np.where(pb[1:] <= pb[:-1], qb[:-1], 0)
        ea = np.where(pa[1:] <= pa[:-1], qa[1:], 0) - np.where(pa[1:] >= pa[:-1], qa[:-1], 0)
        e[1:] += eb - ea
    e[0] = np.nan
    return e


def _dist_to_notional(p, q, mid, x, side):
    """bps distance from mid to the level where cumulative notional first reaches x (last level if never)."""
    cum = np.cumsum(p * q, axis=1)
    hit = cum >= x
    idx = np.where(hit.any(1), hit.argmax(1), p.shape[1] - 1)
    px = p[np.arange(len(p)), idx]
    return (mid - px) / mid * 1e4 if side == "b" else (px - mid) / mid * 1e4


def snap_features(day: str) -> pd.DataFrame:
    b = xyz.load_book(SRC / "orderbook" / f"{day}.parquet")
    bp, bq, bn, ap, aq, an = (b[k] for k in ("bp", "bq", "bn", "ap", "aq", "an"))
    ok = np.isfinite(bp).all(1) & np.isfinite(ap).all(1) & (ap[:, 0] > bp[:, 0])
    bp, bq, bn, ap, aq, an = (x[ok] for x in (bp, bq, bn, ap, aq, an))
    mid = (bp[:, 0] + ap[:, 0]) / 2
    f = {"ex": b["t_ex"][ok], "rx": b["t_rx"][ok], "mid": mid, "bid": bp[:, 0], "ask": ap[:, 0]}
    f["spread_bps"] = (ap[:, 0] - bp[:, 0]) / mid * 1e4
    f["spread_ticks"] = np.round((ap[:, 0] - bp[:, 0]) / TICK)
    for L in (1, 3, 5, 10, 20):
        sb, sa = bq[:, :L].sum(1), aq[:, :L].sum(1)
        f[f"obi_{L}"] = (sb - sa) / (sb + sa)
    w = 1.0 / np.arange(1, 21)
    sb, sa = (bq * w).sum(1), (aq * w).sum(1)
    f["wobi"] = (sb - sa) / (sb + sa)
    micro = (bp[:, 0] * aq[:, 0] + ap[:, 0] * bq[:, 0]) / (bq[:, 0] + aq[:, 0])
    f["micro_dev_bps"] = (micro - mid) / mid * 1e4
    for L in (1, 5, 20):
        f[f"ldep_b{L}"] = np.log1p((bp[:, :L] * bq[:, :L]).sum(1))
        f[f"ldep_a{L}"] = np.log1p((ap[:, :L] * aq[:, :L]).sum(1))
    for L in (1, 5):
        cb, ca = bn[:, :L].sum(1), an[:, :L].sum(1)
        f[f"cnt_imb_{L}"] = (cb - ca) / (cb + ca)
    f["lsz_b1"] = np.log1p(bq[:, 0] / np.maximum(bn[:, 0], 1))
    f["lsz_a1"] = np.log1p(aq[:, 0] / np.maximum(an[:, 0], 1))
    for x in (10_000, 50_000):
        db, da = _dist_to_notional(bp, bq, mid, x, "b"), _dist_to_notional(ap, aq, mid, x, "a")
        f[f"dist_b{x // 1000}k"], f[f"dist_a{x // 1000}k"] = db, da
        f[f"dist_asym{x // 1000}k"] = db - da
    f["gap_b12_ticks"] = np.round((bp[:, 0] - bp[:, 1]) / TICK)
    f["gap_a12_ticks"] = np.round((ap[:, 1] - ap[:, 0]) / TICK)
    d1 = (bq[:, 0] + aq[:, 0])
    f["ofi1_n"] = _ofi(bp, bq, ap, aq, 1) / np.r_[np.nan, (d1[1:] + d1[:-1]) / 2]
    d5 = bq[:, :5].sum(1) + aq[:, :5].sum(1)
    f["ofi5_n"] = _ofi(bp, bq, ap, aq, 5) / np.r_[np.nan, (d5[1:] + d5[:-1]) / 2]
    out = pd.DataFrame(f)
    for c in out.columns:
        if c not in ("ex", "rx"):
            out[c] = out[c].astype(np.float64 if c in ("mid", "bid", "ask") else np.float32)
    return out


def complete_days() -> list[str]:
    sets = [{p.stem for p in (SRC / k).glob("*.parquet")} for k in ("orderbook", "trades", "mark_price", "open_interest")]
    return sorted(set.intersection(*sets))


def load_snaps(days):
    CACHE.mkdir(parents=True, exist_ok=True)
    parts = []
    for i, day in enumerate(days):
        p = CACHE / f"snap_{day}.parquet"
        if not p.exists():
            snap_features(day).to_parquet(p, index=False)
            if i % 10 == 0:
                log(f"book features {day} ({i + 1}/{len(days)})")
        parts.append(pd.read_parquet(p))
    s = pd.concat(parts, ignore_index=True).sort_values("ex", kind="stable").drop_duplicates("ex")
    return s.reset_index(drop=True)


def load_trades(days):
    t = pd.concat([xyz.load_trades(SRC / "trades" / f"{d}.parquet") for d in days], ignore_index=True)
    return t.sort_values(["t_ex", "t_rx"], kind="stable").reset_index(drop=True)


def load_mark_oi(days):
    m = pd.concat([xyz.load_mark(SRC / "mark_price" / f"{d}.parquet") for d in days], ignore_index=True)
    o = pd.concat([xyz.load_oi(SRC / "open_interest" / f"{d}.parquet") for d in days], ignore_index=True)
    m = m.sort_values("t_rx", kind="stable").reset_index(drop=True)
    o = o.sort_values("t_rx", kind="stable").reset_index(drop=True)
    return m, o


# ------------------------------------------------------------------------------------------------
# label
# ------------------------------------------------------------------------------------------------
@nb.njit(cache=True)
def barrier_label(dec_k, s_ex, s_mid, s_spr, tr_ex, tr_px, tr_sign, H, d, gap):
    n = len(dec_k)
    y = np.full(n, -1, np.int8)
    t_hit = np.full(n, -1, np.int64)
    r_exit = np.full(n, np.nan)
    r_end = np.full(n, np.nan)
    ns, nt = len(s_ex), len(tr_ex)
    it = 0
    for r in range(n):
        k = dec_k[r]
        t0 = s_ex[k]
        ref = s_mid[k]
        up = ref * np.exp(d / 1e4)
        dn = ref * np.exp(-d / 1e4)
        half = ref * s_spr[k] / 2e4
        tend = t0 + H
        # validity: a snapshot after tend within gap and no internal gap > gap
        m = k + 1
        ok = True
        last_mid = ref
        hu, hd = -1, -1
        pu, pd_ = 0.0, 0.0
        prev = t0
        while m < ns and s_ex[m] <= tend:
            if s_ex[m] - prev > gap:
                ok = False
                break
            if hu < 0 and s_mid[m] >= up:
                hu, pu = s_ex[m], s_mid[m]
            if hd < 0 and s_mid[m] <= dn:
                hd, pd_ = s_ex[m], s_mid[m]
            last_mid = s_mid[m]
            prev = s_ex[m]
            m += 1
        if not ok or m >= ns or s_ex[m] - prev > gap:
            continue
        while it < nt and tr_ex[it] <= t0:
            it += 1
        i = it
        while i < nt and tr_ex[i] <= tend:
            te = tr_ex[i]
            if tr_sign[i] < 0 and tr_px[i] >= up and (hu < 0 or te < hu):
                hu, pu = te, tr_px[i] + half
            if tr_sign[i] > 0 and tr_px[i] <= dn and (hd < 0 or te < hd):
                hd, pd_ = te, tr_px[i] - half
            i += 1
        r_end[r] = np.log(last_mid / ref) * 1e4
        if hu >= 0 and hd >= 0 and hu == hd:
            continue
        if hu >= 0 and (hd < 0 or hu < hd):
            y[r], t_hit[r], r_exit[r] = 2, hu - t0, np.log(pu / ref) * 1e4
        elif hd >= 0:
            y[r], t_hit[r], r_exit[r] = 0, hd - t0, np.log(pd_ / ref) * 1e4
        else:
            y[r], t_hit[r], r_exit[r] = 1, H, np.log(last_mid / ref) * 1e4
    return y, t_hit, r_exit, r_end


@nb.njit(cache=True)
def slice_max_min(x, start, end):
    n = len(start)
    hi = np.full(n, np.nan)
    lo = np.full(n, np.nan)
    for r in range(n):
        if end[r] > start[r]:
            h, l_ = x[start[r]], x[start[r]]
            for i in range(start[r] + 1, end[r]):
                h = max(h, x[i])
                l_ = min(l_, x[i])
            hi[r], lo[r] = h, l_
    return hi, lo


# ------------------------------------------------------------------------------------------------
# features at decision times
# ------------------------------------------------------------------------------------------------
def build(days, hs, ds):
    s = load_snaps(days)
    tr = load_trades(days)
    mk, oi = load_mark_oi(days)
    log(f"{len(days)} days {days[0]}..{days[-1]}: {len(s):,} snapshots, {len(tr):,} trades, {len(mk):,} mark rows")

    s_ex = s.ex.to_numpy(np.int64)
    s_rx = np.maximum.accumulate(s.rx.to_numpy(np.int64))      # available only after all earlier books arrived
    mid = s.mid.to_numpy()
    k = np.arange(1, len(s))
    t = s_ex[k] - LAT_MS
    j = np.searchsorted(s_rx, t, side="right") - 1
    keep = (j >= 0) & (t - s_ex[np.maximum(j, 0)] <= GAP_MS) & (s_ex[k] - s_ex[k - 1] <= GAP_MS)
    k, t, j = k[keep], t[keep], j[keep]
    log(f"decisions {len(k):,}  book age at t median {np.median(t - s_ex[j]) / 1e3:.2f} s")

    F = {"t": t, "t_ref": s_ex[k], "ref_mid": mid[k], "ref_spread_bps": s.spread_bps.to_numpy()[k]}
    F["book_age_s"] = (t - s_ex[j]) / 1e3
    snap_cols = [c for c in s.columns if c not in ("ex", "rx", "mid", "bid", "ask")]
    for c in snap_cols:
        F[c] = s[c].to_numpy()[j]
    obi1, obi5 = s.obi_1.to_numpy(), s.obi_5.to_numpy()
    jp = np.maximum(j - 1, 0)
    F["d_obi1"], F["d_obi5"] = obi1[j] - obi1[jp], obi5[j] - obi5[jp]
    F["ret_snap1_bps"] = np.log(mid[j] / mid[jp]) * 1e4

    # book-mid returns, realised vol, summed OFI over time windows ending at ex_j
    lmid = np.log(mid)
    for w in BOOK_W:
        i0 = np.searchsorted(s_ex, s_ex[j] - w * 1000, side="right") - 1
        F[f"ret_b{w}_bps"] = np.where(i0 >= 0, (lmid[j] - lmid[np.maximum(i0, 0)]) * 1e4, np.nan)
    r2 = np.r_[0, np.diff(lmid) ** 2 * 1e8]
    r2[1:][np.diff(s_ex) > GAP_MS] = 0
    c2 = np.cumsum(r2)
    for w in RV_W:
        i0 = np.searchsorted(s_ex, s_ex[j] - w * 1000, side="right")
        F[f"rv{w}"] = np.sqrt(np.maximum(c2[j] - c2[np.maximum(i0, 0)], 0) * 3600 / w)
    for col in ("ofi1_n", "ofi5_n"):
        c = np.cumsum(np.nan_to_num(s[col].to_numpy(np.float64)))
        for w in OFI_W:
            i0 = np.searchsorted(s_ex, s_ex[j] - w * 1000, side="right")
            F[f"{col}_s{w}"] = c[j] - c[np.maximum(i0 - 1, 0)] * (i0 > 0)

    # trades: available = received by t; windows on exchange time
    te, trx = tr.t_ex.to_numpy(np.int64), np.maximum.accumulate(tr.t_rx.to_numpy(np.int64))
    px, q, sg = tr.price.to_numpy(), tr.qty.to_numpy(), tr.sign.to_numpy()
    ntl = px * q
    a = np.searchsorted(trx, t, side="right")                   # trades [0, a) are known at t
    cs = lambda x: np.r_[0.0, np.cumsum(x)]                     # noqa: E731
    C_q, C_sq, C_n, C_sn, C_ntl, C_sntl = cs(q), cs(q * sg), cs(np.ones_like(q)), cs(sg.astype(float)), cs(ntl), cs(ntl * sg)
    large = ntl >= LARGE_NTL
    C_lsn = cs(ntl * sg * large)
    C_pq = cs(px * q)
    lastpx = np.where(a > 0, px[np.maximum(a - 1, 0)], np.nan)
    ref_book = mid[j]
    i3600 = np.minimum(np.searchsorted(te, t - 3_600_000, side="left"), a)
    ntl_rate = (C_ntl[a] - C_ntl[i3600]) / 3600.0                # $/s over the last hour
    for w in TRADE_W:
        i0 = np.minimum(np.searchsorted(te, t - w * 1000, side="left"), a)
        sq, sn = C_q[a] - C_q[i0], C_n[a] - C_n[i0]
        F[f"tf_imb{w}"] = np.where(sq > 0, (C_sq[a] - C_sq[i0]) / np.maximum(sq, 1e-12), 0)
        F[f"tf_cimb{w}"] = np.where(sn > 0, (C_sn[a] - C_sn[i0]) / np.maximum(sn, 1), 0)
        F[f"tf_ln{w}"] = np.log1p(sn)
        F[f"tf_snr{w}"] = (C_sntl[a] - C_sntl[i0]) / np.maximum(ntl_rate * w, 1.0)
        F[f"tf_lsnr{w}"] = (C_lsn[a] - C_lsn[i0]) / np.maximum(ntl_rate * w, 1.0)
        vwap = (C_pq[a] - C_pq[i0]) / np.maximum(sq, 1e-12)
        F[f"tf_vwap{w}_bps"] = np.where(sq > 0, (vwap - ref_book) / ref_book * 1e4, 0)
        ib = np.minimum(i0, a) - 1                              # last trade before the window
        F[f"tf_ret{w}_bps"] = np.where(ib >= 0, np.log(lastpx / px[np.maximum(ib, 0)]) * 1e4, 0)
    F["tf_ntl_rate_l"] = np.log1p(ntl_rate)
    F["tf_last_gap_bps"] = np.where(a > 0, (lastpx - ref_book) / ref_book * 1e4, 0)
    F["tf_last_sign"] = np.where(a > 0, sg[np.maximum(a - 1, 0)], 0)
    F["tf_since_last_s"] = np.where(a > 0, (t - te[np.maximum(a - 1, 0)]) / 1e3, 3600.0)
    run_id = np.r_[0, np.cumsum(sg[1:] != sg[:-1])]
    first_of_run = np.r_[0, np.flatnonzero(sg[1:] != sg[:-1]) + 1]
    F["tf_run_len"] = np.where(a > 0, np.log1p(a - first_of_run[run_id[np.maximum(a - 1, 0)]]), 0)
    # flow since the (stale) book j was stamped: what the book does not show yet
    ib = np.minimum(np.searchsorted(te, s_ex[j], side="right"), a)
    dep1 = np.expm1(s.ldep_b1.to_numpy()[j]) + np.expm1(s.ldep_a1.to_numpy()[j])
    F["tf_since_book_sntl_d1"] = (C_sntl[a] - C_sntl[ib]) / np.maximum(dep1, 1.0)
    F["tf_since_book_n"] = np.log1p(C_n[a] - C_n[ib])
    has = a > ib
    hi, lo = slice_max_min(px, ib, a)
    bid_j, ask_j = s.bid.to_numpy()[j], s.ask.to_numpy()[j]
    F["tf_sweep_up_bps"] = np.where(has, (hi - ask_j) / ref_book * 1e4, 0)
    F["tf_sweep_dn_bps"] = np.where(has, (bid_j - lo) / ref_book * 1e4, 0)

    # mark / oracle index / funding / open interest
    m_rx = mk.t_rx.to_numpy(np.int64)
    im = np.searchsorted(m_rx, t, side="right") - 1
    okm = im >= 0
    imc = np.maximum(im, 0)
    idx_px, mark_px = mk["index"].to_numpy(), mk.mark.to_numpy()
    F["mark_age_s"] = np.where(okm, (t - m_rx[imc]) / 1e3, np.nan)
    F["idx_gap_bps"] = np.where(okm, (idx_px[imc] - ref_book) / ref_book * 1e4, np.nan)
    F["mark_gap_bps"] = np.where(okm, (mark_px[imc] - ref_book) / ref_book * 1e4, np.nan)
    F["funding"] = np.where(okm, mk.funding.to_numpy()[imc] * 1e4, np.nan)
    for w in (60, 300):
        i0 = np.searchsorted(m_rx, t - w * 1000, side="right") - 1
        F[f"idx_ret{w}_bps"] = np.where(okm & (i0 >= 0), np.log(idx_px[imc] / idx_px[np.maximum(i0, 0)]) * 1e4, np.nan)
    o_rx, o_v = oi.t_rx.to_numpy(np.int64), oi.oi.to_numpy()
    io = np.searchsorted(o_rx, t, side="right") - 1
    for w in (300, 3600):
        i0 = np.searchsorted(o_rx, t - w * 1000, side="right") - 1
        F[f"oi_chg{w}"] = np.where((io >= 0) & (i0 >= 0), np.log(o_v[np.maximum(io, 0)] / o_v[np.maximum(i0, 0)]) * 1e4, np.nan)

    ts = pd.to_datetime(t, unit="ms", utc=True)
    hod = ts.hour + ts.minute / 60
    F["hod_sin"], F["hod_cos"] = np.sin(2 * np.pi * hod / 24), np.cos(2 * np.pi * hod / 24)
    F["weekend"] = (ts.dayofweek >= 5).astype(np.int8)
    F["day"] = ts.strftime("%Y-%m-%d")

    # labels
    spr = s.spread_bps.to_numpy(np.float64)
    for H in hs:
        for d in ds:
            y, th, rx_, re_ = barrier_label(k, s_ex, mid, spr, te, px, sg.astype(np.int64), H * 1000, d, GAP_MS)
            tag = f"h{H}_d{int(round(d * 10))}"
            F[f"y_{tag}"], F[f"th_{tag}"], F[f"rx_{tag}"] = y, th, rx_.astype(np.float32)
            F[f"rend_h{H}"] = re_.astype(np.float32)
            v = y >= 0
            log(f"label {tag}: valid {v.mean():.3f}  fall/time/rise = "
                + " / ".join(f"{(y[v] == c).mean():.3f}" for c in (0, 1, 2)))
    df = pd.DataFrame(F)
    for c in df.columns:
        if df[c].dtype == np.float64 and c not in ("ref_mid",):
            df[c] = df[c].astype(np.float32)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h", default="15,30,60")
    ap.add_argument("--d", default="1.2,1.8")
    ap.add_argument("--days", default="", help="first,last day (default: every complete day)")
    a = ap.parse_args()
    days = complete_days()
    if a.days:
        lo, hi = a.days.split(",")
        days = [d for d in days if lo <= d <= hi]
    hs = tuple(int(x) for x in a.h.split(","))
    ds = tuple(float(x) for x in a.d.split(","))
    OUT.mkdir(parents=True, exist_ok=True)
    df = build(days, hs, ds)
    path = OUT / "dataset.parquet"
    df.to_parquet(path, index=False)
    feats = [c for c in df.columns if not c.startswith(("y_", "th_", "rx_", "rend_")) and c not in
             ("t", "t_ref", "ref_mid", "ref_spread_bps", "day")]
    log(f"wrote {path}: {len(df):,} rows, {len(feats)} features, {os.path.getsize(path) / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
