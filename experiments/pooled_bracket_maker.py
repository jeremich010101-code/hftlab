"""hftlab bracket-label experiment on pooled BTC + ETH + SOL (whole 363-day history), with a MAKER entry and TAKER exits.

Label = hftlab bracket label exactly as in the lab runs (dataset.bracket_labels, label.side = both):
  fall (short): best ask goes below bid_e (1 - d) inside (t_e, t_e + H] before it reaches bid_e (1 + d)   (stop 1x)
  rise (long) : best bid goes above ask_e (1 + d) before it reaches ask_e (1 - d)
  t_e = first raw snapshot after t and after t + 500 ms (entry_book = next, hftlab default since 2026-11-09).
  H = 1200 s, d in {15, 20} bps, stop_mult 1.0, look-back 1200 s (all 277 features).
Model = hftlab LGBAdapter with the exp_20261109_131648_32e788 parameters (600 trees, lr .05, 31 leaves, subsample .8,
  colsample .7, lambda 1, min_child 200, early stop 50, class_weight balanced), Platt calibration on validation, one fall
  and one rise model trained on the three coins pooled.
Split = hftlab chronological 60 / 20 / 20 over 2025-09-29 .. 2026-11-04 (day-aligned, purged by H + latency + stale + 60 s).
  Train / validation rows on a 30 s grid (RAM; 1200 s labels of neighbouring 5 s rows are near-identical), test on every
  5 s row (the lab decision grid).
Signals = hftlab combine rule "stronger" (direction.fit_rule / apply_rule), thresholds = per-coin validation quantile
  (top 5 % per side = lab default, and top 1 %).
Backtest (own simulator; hftlab's backtest has taker entries only), $1000 notional per trade, account-wide limit of
  max_positions open positions / working orders across the three coins (5 or 10):
  entry modes, all from the entry snapshot t_e:
    taker        buy ask(t_e) / sell bid(t_e)                                                        fee 4.5 + 4.5
    maker_ideal  limit at bid(t_e) (long) / ask(t_e) (short), assumed filled at t_e (upper bound)      fee 1.5 + 4.5
    maker_touch  same limit, filled at the first trade AT or through the limit within 60 s (front of queue)
    maker_thru   same limit, filled at the first trade strictly THROUGH the limit within 60 s (conservative)
    unfilled after 60 s -> cancelled (the slot was occupied while the order worked)
  exits (taker): target / stop barriers measured from the entry price, triggered on the touch of the 5 s book
    (long: bid > entry (1 + d) target, bid <= entry (1 - d) stop; short mirrors on the ask), else time exit at fill + H;
    the market order arrives 500 ms after the trigger and fills at the touch of the book as of then ($1000 << top depth).
  Funding ignored (<= ~0.05 bps per 20-min trade). Random-side control at the same signal times.

Usage: .venv/Scripts/python -u -m experiments.pooled_bracket_maker
Output: results/pooled_bracket_maker/ model_metrics.csv, backtest.csv, trades_*.parquet, preds_test.parquet, run.log
"""
from __future__ import annotations

import gc
import time

import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import roc_auc_score

from hftlab import config as C
from hftlab import dataset as D
from hftlab import direction as DR
from hftlab.experiment import Calibrator
from hftlab.labels import BracketBook, bracket_outcome, OUT_TP, OUT_SL, OUT_TIME
from hftlab.models import make_adapter, validate_params
from hftlab.splits import assign, boundaries
from experiments.prep_more_data import cfg as ds_cfg
from experiments.maker_sim import load_market

OUT = C.ROOT / "results" / "pooled_bracket_maker"
OUT.mkdir(parents=True, exist_ok=True)
SYMS = ("BTC", "ETH", "SOL")
H = 1200
LOOKBACK = 1200
TARGETS = (15, 20)
STOP = 1.0
LAT, STALE, EMB = 500, 30_000, 60_000
TV_GRID_MS = 30_000
QS = (0.05, 0.01)
MAXPOS = (5, 10)
SIZE_USD = 1000.0
TAKER, MAKER = 4.5, 1.5
WAIT_MS = 60_000
MODES = ("taker", "maker_ideal", "maker_touch", "maker_thru")
LGB = {"n_estimators": 600, "learning_rate": 0.05, "num_leaves": 31, "max_depth": -1, "subsample": 0.8, "colsample_bytree": 0.7,
       "reg_lambda": 1, "min_child_samples": 200, "early_stopping_rounds": 50, "class_weight": "balanced"}
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def manifests():
    return {s: D.prepare(ds_cfg(f"{s}_long"), log=lambda *_: None) for s in SYMS}


def split_parts(mans):
    s = min(m["period"]["start_ms"] for m in mans.values())
    e = max(m["period"]["end_ms"] for m in mans.values())
    return boundaries(s, e, C.SplitConfig())


def load_rows(man, cols, parts, which):
    """Rows like dataset.load_dataset (period, valid 1200 s window, fresh book, >= look-back history), partition from
    hftlab.splits.assign (purged). which = 'tv' (train + val on the 30 s grid) or 'test' (every 5 s row)."""
    fdir = C.PREP_DIR / "features" / man["keys"]["features"]
    ldir = C.PREP_DIR / "labels" / man["keys"]["labels"]
    s_ms, e_ms = man["period"]["start_ms"], man["period"]["end_ms"]
    t_test0 = parts[2].start
    T, P, B, A, X = [], [], [], [], []
    for d in man["days"]:
        d_ms = int(pd.Timestamp(d, tz="UTC").value // 10**6)
        if which == "test" and d_ms + 86_400_000 <= t_test0:
            continue
        if which == "tv" and d_ms >= t_test0:
            continue
        fe = pl.read_parquet(fdir / f"{d}.parquet", columns=["t", "bid", "ask", "since_gap_s", "valid_now"] + cols)
        lv = pl.read_parquet(ldir / f"{d}.parquet", columns=[f"fwd_valid_{H}"])[f"fwd_valid_{H}"].to_numpy()
        t = fe["t"].to_numpy()
        part, _ = assign(t, parts, H * 1000 + LAT + STALE, EMB)
        keep = ((t >= s_ms) & (t < e_ms) & lv & (t + H * 1000 <= e_ms) & (fe["since_gap_s"].to_numpy() >= LOOKBACK)
                & fe["valid_now"].to_numpy())
        if which == "tv":
            keep &= ((part == "train") | (part == "val")) & (t % TV_GRID_MS == 0)
        else:
            keep &= part == "test"
        if not keep.any():
            continue
        f = fe.filter(pl.Series(keep))
        T.append(f["t"].to_numpy()); P.append(part[keep]); B.append(f["bid"].to_numpy()); A.append(f["ask"].to_numpy())
        X.append(f.select(cols).to_numpy().astype(np.float32))
    return np.concatenate(T), np.concatenate(P), np.concatenate(B), np.concatenate(A), np.vstack(X)


def labels(man, t, bid, ask):
    """{d: (y_fall, y_rise)} from hftlab's bracket label (entry_book next, latency 500 ms)."""
    out = {}
    for d in TARGETS:
        br = D.bracket_labels(man, t, bid, ask, np.ones(len(t), bool), d, H, STOP, "next", LAT)
        out[d] = (br["y_fall"], br["y_rise"])
    return out


# ------------------------------------------------------------------ phase 1: train
def train(mans, cols, parts):
    data = {}
    for s in SYMS:
        t, p, b, a, X = load_rows(mans[s], cols[s], parts, "tv")
        if cols[s] != cols["common"]:
            X = X[:, [cols[s].index(c) for c in cols["common"]]]
        y = labels(mans[s], t, b, a)
        ok = np.isfinite(y[TARGETS[0]][0]) & np.isfinite(y[TARGETS[0]][1])
        for d in TARGETS:
            ok &= np.isfinite(y[d][0]) & np.isfinite(y[d][1])
        data[s] = {"t": t[ok], "part": p[ok], "X": X[ok], "y": {d: (y[d][0][ok], y[d][1][ok]) for d in TARGETS}}
        log(f"{s}: train {np.sum(data[s]['part'] == 'train'):,} val {np.sum(data[s]['part'] == 'val'):,} rows (30 s grid); "
            + " ".join(f"d={d} P(fall) {data[s]['y'][d][0].mean():.3f} P(rise) {data[s]['y'][d][1].mean():.3f}" for d in TARGETS))
        del X
        gc.collect()
    prm = validate_params("lightgbm", LGB)
    models, val_scores, metrics = {}, {}, []
    Xtr = np.vstack([data[s]["X"][data[s]["part"] == "train"] for s in SYMS])
    Xva = np.vstack([data[s]["X"][data[s]["part"] == "val"] for s in SYMS])
    sym_va = np.concatenate([[s] * int(np.sum(data[s]["part"] == "val")) for s in SYMS])
    for d in TARGETS:
        for k, side in enumerate(("fall", "rise")):
            ytr = np.concatenate([data[s]["y"][d][k][data[s]["part"] == "train"] for s in SYMS]).astype(int)
            yva = np.concatenate([data[s]["y"][d][k][data[s]["part"] == "val"] for s in SYMS]).astype(int)
            a = make_adapter("lightgbm", prm, 42, "cpu")
            a.feature_names = cols["common"]
            a.fit(Xtr, ytr, Xva, yva, log=lambda *_: None)
            sv_raw = a.predict_score(Xva)
            cal = Calibrator("platt").fit(sv_raw, yva)
            models[(d, side)] = (a, cal)
            val_scores[(d, side)] = cal(sv_raw)
            log(f"d={d} {side}: n_train {len(ytr):,} pos {ytr.mean():.3f} | best iter {a.best_iter} | val AUC "
                f"{roc_auc_score(yva, sv_raw):.4f}")
    yv = {d: {side: np.concatenate([data[s]["y"][d][k][data[s]["part"] == "val"] for s in SYMS]) for k, side in enumerate(("fall", "rise"))}
          for d in TARGETS}
    del Xtr, Xva
    gc.collect()
    return models, val_scores, sym_va, yv


def model_metrics(seg, sym, d, yf, yr, pf, pr, rule):
    dd = DR.direction_diagnostics(yf, yr, pf, pr, rule["thr_fall"], rule["thr_rise"])
    return {"segment": seg, "sym": sym, "target_bps": d, "n": len(yf), "auc_fall": roc_auc_score(yf, pf), "auc_rise": roc_auc_score(yr, pr),
            "prev_fall": dd["prev_fall"], "prev_rise": dd["prev_rise"], "both_hit_rate": dd["both_hit_rate"],
            "score_corr": dd["score_corr"], "direction_auc": dd["direction_auc"],
            "excl_short_precision": dd["exclusive_short_precision"], "excl_short_wrong_side": dd["exclusive_short_wrong_side_rate"],
            "excl_long_precision": dd["exclusive_long_precision"], "excl_long_wrong_side": dd["exclusive_long_wrong_side_rate"],
            "mean_p_fall": float(pf.mean()), "mean_p_rise": float(pr.mean())}


# ------------------------------------------------------------------ phase 3: execution
def simulate_entries(t, side, mk, mode, d, test_end):
    """Per candidate: fill time (-1 none), entry px, occupancy end, exit reason, gross bps. Independent of positions."""
    bt, bb, ba, tt, tp = mk
    n = len(t)
    k = np.maximum(np.searchsorted(bt, t + LAT, side="left"), np.searchsorted(bt, t, side="right"))
    kc = np.clip(k, 0, len(bt) - 1)
    ok = (k < len(bt)) & (bt[kc] - (t + LAT) <= STALE)
    te = bt[kc]
    tf = np.where(ok, te, -1).astype(np.int64)
    if mode == "taker":
        px = np.where(side > 0, ba[kc], bb[kc])
    else:
        px = np.where(side > 0, bb[kc], ba[kc])
    occ_end = np.where(ok, te, t + LAT)
    if mode in ("maker_touch", "maker_thru"):
        touch = mode == "maker_touch"
        lo = np.searchsorted(tt, te, side="right")
        hi = np.searchsorted(tt, te + WAIT_MS, side="right")
        tf[:] = -1
        occ_end = te + WAIT_MS
        for i in np.flatnonzero(ok):
            seg = tp[lo[i]:hi[i]]
            if not len(seg):
                continue
            if side[i] > 0:
                j = np.flatnonzero(seg <= px[i] if touch else seg < px[i])
            else:
                j = np.flatnonzero(seg >= px[i] if touch else seg > px[i])
            if len(j):
                tf[i] = tt[lo[i] + j[0]]
    tf[(tf >= 0) & (tf + H * 1000 + LAT + STALE >= test_end)] = -2       # boundary skip (no position, no slot)
    reason = np.full(n, -1, np.int8)
    gross = np.full(n, np.nan)
    book = mk_book(mk)
    for s in (1, -1):
        m = (tf >= 0) & (side == s)
        if not m.any():
            continue
        r = bracket_outcome(book, tf[m], px[m], H * 1000, d, STOP, s)
        ix = np.clip(r["i_exit"], 0, len(bt) - 1)
        evt = np.where(r["outcome"] == OUT_TIME, tf[m] + H * 1000, bt[ix])
        arr = evt + LAT
        kx = np.searchsorted(bt, arr, side="right") - 1
        stale = (kx < 0) | (arr - bt[np.clip(kx, 0, None)] > STALE)
        kx = np.where(stale, np.minimum(np.searchsorted(bt, arr, side="left"), len(bt) - 1), kx)
        xpx = bb[kx] if s > 0 else ba[kx]
        reason[m] = r["outcome"]
        gross[m] = s * (xpx / px[m] - 1) * 1e4
        occ_end[m] = np.maximum(bt[kx], arr)
    bad = (tf >= 0) & ((reason < 0) | ~np.isfinite(gross))
    tf[bad] = -2
    return tf, occ_end, reason, gross


_BOOKS = {}


def mk_book(mk):
    key = id(mk[0])
    if key not in _BOOKS:
        _BOOKS.clear()
        _BOOKS[key] = BracketBook(mk[0], mk[1], mk[2])
    return _BOOKS[key]


def portfolio(cands: pd.DataFrame, maxpos: int):
    """Account-wide position limit across coins; working orders occupy a slot. Returns the taken rows."""
    cands = cands[cands.tf != -2].sort_values("t", kind="stable")
    t, tf, oe = cands.t.to_numpy(), cands.tf.to_numpy(), cands.occ_end.to_numpy()
    open_until = []
    take = np.zeros(len(t), bool)
    for i in range(len(t)):
        open_until = [x for x in open_until if x > t[i]]
        if len(open_until) >= maxpos:
            continue
        open_until.append(oe[i])
        take[i] = tf[i] >= 0
    return cands[take]


def run():
    mans = manifests()
    parts = split_parts(mans)
    log("split: " + " | ".join(f"{p.name} {p.as_dict()['start'][:10]}..{p.as_dict()['end'][:10]}" for p in parts))
    cols = {s: [c for c, w in mans[s]["feature_windows"].items() if w <= LOOKBACK] for s in SYMS}
    cols["common"] = [c for c in cols["SOL"] if all(c in cols[s] for s in SYMS)]
    log(f"{len(cols['common'])} features")
    models, val_scores, sym_va, yv = train(mans, cols, parts)

    # thresholds per coin from its own validation scores (lab default: top 5 % per side, stronger rule)
    rules = {}
    mm = []
    for d in TARGETS:
        for q in QS:
            cc = C.CombineConfig(rule="stronger", top_quantile=q)
            for s in SYMS:
                m = sym_va == s
                rules[(d, q, s)] = (DR.fit_rule(val_scores[(d, "fall")][m], val_scores[(d, "rise")][m], cc), cc)
        for s in SYMS:
            m = sym_va == s
            mm.append(model_metrics("val", s, d, yv[d]["fall"][m].astype(int), yv[d]["rise"][m].astype(int),
                                    val_scores[(d, "fall")][m], val_scores[(d, "rise")][m], rules[(d, 0.05, s)][0]))

    # phase 2: test predictions on every 5 s row
    test_end = parts[2].end
    preds = []
    for s in SYMS:
        t, _, b, a, X = load_rows(mans[s], cols[s], parts, "test")
        if cols[s] != cols["common"]:
            X = X[:, [cols[s].index(c) for c in cols["common"]]]
        y = labels(mans[s], t, b, a)
        ok = np.ones(len(t), bool)
        for d in TARGETS:
            ok &= np.isfinite(y[d][0]) & np.isfinite(y[d][1])
        df = {"sym": [s] * int(ok.sum()), "t": t[ok]}
        for d in TARGETS:
            for side in ("fall", "rise"):
                a_, cal = models[(d, side)]
                df[f"p_{side}_{d}"] = cal(a_.predict_score(X[ok]))
            df[f"y_fall_{d}"], df[f"y_rise_{d}"] = y[d][0][ok].astype(np.int8), y[d][1][ok].astype(np.int8)
        preds.append(pl.DataFrame(df))
        del X
        gc.collect()
        log(f"{s}: test {int(ok.sum()):,} rows predicted")
    P = pl.concat(preds).to_pandas()
    pl.from_pandas(P).write_parquet(OUT / "preds_test.parquet")
    for d in TARGETS:
        for s in SYMS:
            Q = P[P.sym == s]
            mm.append(model_metrics("test", s, d, Q[f"y_fall_{d}"].to_numpy(), Q[f"y_rise_{d}"].to_numpy(),
                                    Q[f"p_fall_{d}"].to_numpy(), Q[f"p_rise_{d}"].to_numpy(), rules[(d, 0.05, s)][0]))
        Q = P
        r_all = DR.fit_rule(val_scores[(d, "fall")], val_scores[(d, "rise")], C.CombineConfig(rule="stronger"))
        mm.append(model_metrics("test", "pooled", d, Q[f"y_fall_{d}"].to_numpy(), Q[f"y_rise_{d}"].to_numpy(),
                                Q[f"p_fall_{d}"].to_numpy(), Q[f"p_rise_{d}"].to_numpy(), r_all))
    pd.DataFrame(mm).to_csv(OUT / "model_metrics.csv", index=False)
    for r in mm:
        log(f"{r['segment']:<4} {r['sym']:<6} d={r['target_bps']} AUC fall {r['auc_fall']:.4f} rise {r['auc_rise']:.4f} | direction AUC "
            f"{r['direction_auc'] if r['direction_auc'] is None else round(r['direction_auc'], 4)} | excl short prec "
            f"{r['excl_short_precision']} wrong {r['excl_short_wrong_side']} | long prec {r['excl_long_precision']} wrong {r['excl_long_wrong_side']}")

    # phase 3: candidates per coin -> execution simulation -> account-wide portfolio
    rng = np.random.default_rng(7)
    cand = {}
    t_min, t_max = int(P.t.min()), int(P.t.max())
    days = pd.date_range(pd.to_datetime(t_min, unit="ms").normalize(), pd.to_datetime(t_max, unit="ms").normalize()
                         + pd.Timedelta(days=1)).strftime("%Y-%m-%d").tolist()
    for s in SYMS:
        mk = load_market(s, days)
        log(f"{s}: book {len(mk[0]):,} snapshots, {len(mk[3]):,} trades")
        Q = P[P.sym == s]
        for d in TARGETS:
            for q in QS:
                rule, cc = rules[(d, q, s)]
                side, strength = DR.apply_rule(Q[f"p_fall_{d}"].to_numpy(), Q[f"p_rise_{d}"].to_numpy(), rule, cc)
                sel = side != 0
                t = Q.t.to_numpy()[sel]
                sides = {"model": side[sel].astype(int), "random": rng.choice([-1, 1], int(sel.sum()))}
                for src, sd in sides.items():
                    for mode in MODES:
                        tf, oe, reason, gross = simulate_entries(t, sd, mk, mode, d, test_end)
                        cand[(s, d, q, src, mode)] = pd.DataFrame({"sym": s, "t": t, "side": sd, "tf": tf, "occ_end": oe,
                                                                   "reason": reason, "gross": gross})
                log(f"{s} d={d} q={q}: {int(sel.sum()):,} signals ({np.mean(side[sel] < 0):.0%} short)")
        del mk
        _BOOKS.clear()
        gc.collect()

    rows = []
    for d in TARGETS:
        for q in QS:
            for src in ("model", "random"):
                for mode in MODES:
                    allc = pd.concat([cand[(s, d, q, src, mode)] for s in SYMS])
                    n_sig = len(allc)
                    fill_rate = float((allc.tf >= 0).sum() / max((allc.tf != -2).sum(), 1))
                    fee = 2 * TAKER if mode == "taker" else MAKER + TAKER
                    for mp in MAXPOS:
                        tk = portfolio(allc, mp)
                        net = tk.gross - fee
                        mon = pd.to_datetime(tk.t, unit="ms").dt.to_period("M")
                        bym = (net * SIZE_USD / 1e4).groupby(mon).sum()
                        rec = {"target_bps": d, "top_q": q, "sides": src, "entry": mode, "max_positions": mp, "fee_rt_bps": fee,
                               "signals": n_sig, "fill_rate": fill_rate, "trades": len(tk),
                               "tp_rate": float((tk.reason == OUT_TP).mean()), "sl_rate": float((tk.reason == OUT_SL).mean()),
                               "time_rate": float((tk.reason == OUT_TIME).mean()), "win_rate": float((tk.gross > 0).mean()),
                               "gross_bps": float(tk.gross.mean()), "gross_se": float(tk.gross.std(ddof=1) / np.sqrt(len(tk))),
                               "net_bps": float(net.mean()), "net_usd": float(net.sum() * SIZE_USD / 1e4),
                               "gross_usd": float(tk.gross.sum() * SIZE_USD / 1e4),
                               "months_pos": int((bym > 0).sum()), "months": len(bym)}
                        for s in SYMS:
                            x = tk[tk.sym == s]
                            rec[f"{s}_trades"] = len(x)
                            rec[f"{s}_gross_bps"] = float(x.gross.mean()) if len(x) else np.nan
                            rec[f"{s}_tp_rate"] = float((x.reason == OUT_TP).mean()) if len(x) else np.nan
                        rows.append(rec)
                        if src == "model" or mode in ("taker", "maker_thru"):
                            log(f"d={d} q={q} {src:<6} {mode:<11} maxpos {mp:>2}: trades {len(tk):>6} fill {fill_rate:.0%} TP {rec['tp_rate']:.3f} "
                                f"SL {rec['sl_rate']:.3f} win {rec['win_rate']:.3f} gross {rec['gross_bps']:+.2f}±{rec['gross_se']:.2f} "
                                f"net {rec['net_bps']:+.2f} bps = ${rec['net_usd']:+,.0f} (months + {rec['months_pos']}/{rec['months']})")
                        if src == "model" and mp == MAXPOS[0]:
                            tk.to_parquet(OUT / f"trades_d{d}_q{q}_{mode}.parquet")
            pd.DataFrame(rows).to_csv(OUT / "backtest.csv", index=False)


if __name__ == "__main__":
    run()
    log(f"done -> {OUT}")
