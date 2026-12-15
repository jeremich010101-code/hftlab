"""Rolling-window retraining evaluation (split.mode == "rolling").

This is the original repo's design (retrain on recent data, predict the next block), made valid
following the 2026-11-03 analysis of its pros and cons:

  original                                   here
  ---------------------------------------    -----------------------------------------------------
  train 1800 s, test 10 s, step 10 s         train `roll_train_s`, test block `roll_test_s` >= H,
                                             step = one test block (non-overlapping test blocks)
  no gap: last 600 s of train labels         every training / inner-validation label window closes
  look into the test block                   before the next stage: t + H + embargo <= boundary
  GridSearchCV(cv=5) KFold in the window     purged chronological inner validation (last part of the
                                             window) for early stopping, calibration and threshold
  per-block accuracy / F1 (0-or-1, F1=0      all out-of-sample predictions pooled, then metrics;
  when a block has no positives)             per-window metrics only as a stability diagnostic
  no naive baseline                          dummy prior, logistic regression and a causal
                                             "last observable label" persistence baseline
  one morning                                any period; the last `holdout_frac` is a final holdout
                                             segment, reported separately from development

Learned preprocessing is refit inside every window on that window's training rows only.
Trades are simulated per test block and never cross the block's end (boundary_skip).
"""
from __future__ import annotations

import json
import time
from functools import lru_cache

import numpy as np
import pandas as pd

from . import backtest as BT
from . import config as C
from . import dataset as D
from . import metrics as MT
from .models import make_adapter, resource_warnings
from .splits import last_label_scores, rolling_layout, window_indices

TRAIN_PRED_CAP = 20_000   # in-sample predictions kept per window for the (in-sample) train diagnostics


class BookCache:
    """Per-UTC-day book cache for the backtest (keeps at most a few days in memory)."""

    def __init__(self, man):
        self.man = man
        self._day = lru_cache(maxsize=6)(self._load_day)

    def _load_day(self, d0: int):
        return D.load_book_window(self.man, d0, d0 + 86_400_000 - 1)

    def range(self, t0: int, t1: int) -> dict:
        day = 86_400_000
        parts = [self._day(d) for d in range((t0 // day) * day, t1 + 1, day)]
        parts = [p for p in parts if len(p["t"])]
        if not parts:
            return D.load_book_window(self.man, t0, t1)
        out = {k: np.concatenate([p[k] for p in parts]) for k in ("t", "bp", "bq", "ap", "aq")}
        m = (out["t"] >= t0) & (out["t"] <= t1)
        out = {k: v[m] for k, v in out.items()}
        out["mk_t"], out["mk_fund"] = parts[0]["mk_t"], parts[0]["mk_fund"]
        if len(parts) > 1:
            out["mk_t"] = np.concatenate([p["mk_t"] for p in parts])
            out["mk_fund"] = np.concatenate([p["mk_fund"] for p in parts])
        out["max_gap_ms"] = parts[0]["max_gap_ms"]
        return out


def run_rolling(cfg: C.ExperimentConfig, man: dict, data: dict, eid: str, log, progress, check, warnings: list,
                device: str, params: dict, long: bool = False) -> dict:
    X, y, t = data["X"], data["y"], data["t"]
    Xv = X.values
    s_ms, e_ms = man["period"]["start_ms"], man["period"]["end_ms"]
    H_ms, emb_ms = cfg.label.horizon_s * 1000, cfg.split.embargo_s * 1000
    sp = cfg.split
    wins, h0 = rolling_layout(s_ms, e_ms, sp, H_ms, emb_ms)
    if len(wins) > sp.max_windows:
        raise ValueError(f"rolling layout has {len(wins)} windows (> max_windows {sp.max_windows}); "
                         "use a longer test block or raise max_windows")
    log(f"[rolling] {len(wins)} windows: train {sp.roll_train_s}s ({sp.roll_scheme}), inner-val {sp.roll_inner_val_frac:.0%}, "
        f"purge gap H+embargo = {(H_ms + emb_ms) // 1000}s, test block {sp.roll_test_s}s; holdout starts "
        f"{pd.Timestamp(h0, unit='ms', tz='UTC').isoformat() if h0 else 'n/a'}")
    if cfg.backtest.threshold_mode == "val_max_net":
        warnings.append("rolling mode: val_max_net threshold selection is not run per window (cost); "
                        "using the top quantile of each window's inner-validation scores")
    roles = [("model", cfg.model.type, params)]
    if cfg.run_baselines:
        from .models import validate_params
        roles += [("baseline_dummy", "dummy", {}), ("baseline_logreg", "logreg", validate_params("logreg", {}))]
    grid = None
    if cfg.model.type in C.SEQUENCE_MODELS:
        grid = D.load_sequence_grid(man)
        from .nets import SEQ_CHANNELS
        g_t, g_v, g_m = grid["t"].to_numpy(), grid.select(SEQ_CHANNELS).to_numpy(), grid["mask"].to_numpy()
    persist_all = last_label_scores(t, y, H_ms)
    oos = {r: [] for r, _, _ in roles}
    oos_idx, oos_win, oos_thr = [], [], {r: [] for r, _, _ in roles}
    ins = {r: ([], []) for r, _, _ in roles}
    per_window, model_meta, seq_info = [], {}, {}
    t_fit_total = 0.0
    last_adapter = {}
    rng = np.random.default_rng(cfg.model.seed)
    warned = set()
    for wi, w in enumerate(wins):
        check()
        progress(0.08 + 0.6 * wi / len(wins), f"window {wi + 1}/{len(wins)}")
        tr, va, te = window_indices(t, w, H_ms, emb_ms)
        row = {"window": wi, "segment": w["segment"], "train_start": w["train_lo"], "inner_val_start": w["inner"],
               "test_start": w["test_lo"], "test_end": w["test_hi"], "train_rows": int(len(tr)), "val_rows": int(len(va)),
               "test_rows": int(len(te)), "train_pos": int(y[tr].sum()), "val_pos": int(y[va].sum()), "test_pos": int(y[te].sum())}
        if len(te) == 0:
            row["skipped"] = "no test rows"
            per_window.append(row)
            continue
        if len(tr) < 200 or y[tr].sum() < 5 or len(va) < 50:
            row["skipped"] = "too few training/inner-validation rows or positives"
            per_window.append(row)
            log(f"[rolling] window {wi}: skipped ({row['skipped']}: train={len(tr)} pos={int(y[tr].sum())} val={len(va)})")
            continue
        if cfg.model.max_train_rows and len(tr) > cfg.model.max_train_rows:
            pos, neg = tr[y[tr] == 1], tr[y[tr] == 0]
            kp = min(len(pos), cfg.model.max_train_rows // 2)
            tr = np.sort(np.r_[rng.choice(pos, kp, replace=False), rng.choice(neg, cfg.model.max_train_rows - kp, replace=False)])
        for role, mtype, prm in roles:
            dev = device if role == "model" else "cpu"
            a = make_adapter(mtype, prm, cfg.model.seed + wi, dev)
            a.feature_names = list(X.columns)
            kw, kw_p = {}, {}
            if role == "model" and getattr(a, "uses_sequences", False):
                seq_len = a.bind_sequences(g_t, g_v, g_m, cfg.lookback_s, man["seq_resolution_s"], w["inner"])
                seq_info = {"seq_len": seq_len, "resolution_s": man["seq_resolution_s"] * prm["seq_stride"],
                            "base_resolution_s": man["seq_resolution_s"], "channels": g_v.shape[1] + 1,
                            "approx_batch_mb": round(prm["batch_size"] * seq_len * (g_v.shape[1] + 1) * 4 / 2**20, 1)}
                kw = {"t": t[tr], "tv": t[va]}
            if role == "model":
                for msg in resource_warnings(mtype, prm, len(tr), seq_info.get("seq_len"), dev):
                    if msg not in warned:
                        warned.add(msg)
                        warnings.append(msg)
                        log(f"[rolling] WARNING: {msg}")
            t0 = time.time()
            quiet = (lambda *_: None) if wi > 0 else log
            try:
                a.fit(Xv[tr], y[tr], Xv[va], y[va], log=quiet, should_cancel=check_bool(check), **kw)
            except KeyboardInterrupt:
                raise
            if role == "model":
                t_fit_total += time.time() - t0
            pred = (lambda idx: a.predict_score(Xv[idx], t[idx])) if getattr(a, "uses_sequences", False) else (lambda idx: a.predict_score(Xv[idx]))
            sv, ste = pred(va), pred(te)
            calibrated = a.calibrated
            cal_kind = cfg.model.calibration if role == "model" else "none"
            if role == "model" and mtype == "svc" and cal_kind == "none":
                cal_kind = "platt"
            if cal_kind != "none" and 0 < y[va].sum() < len(va):
                from .experiment import Calibrator
                cal = Calibrator(cal_kind).fit(sv, y[va])
                sv, ste = cal(sv), cal(ste)
                calibrated = True
            if cfg.backtest.threshold_mode == "fixed":
                thr = float(cfg.backtest.threshold)
            else:
                thr = float(np.quantile(sv, 1 - cfg.backtest.top_quantile))
            oos[role].append(ste)
            oos_thr[role].append(np.full(len(te), thr))
            ii = tr if len(tr) <= TRAIN_PRED_CAP else np.sort(rng.choice(tr, TRAIN_PRED_CAP, replace=False))
            ins[role][0].append(y[ii])
            ins[role][1].append(pred(ii) if cal_kind == "none" else cal(pred(ii)))
            if role == "model":
                c = MT.classification(y[te], ste, thr, calibrated)
                row.update({"threshold": thr, "test_auc": c.get("roc_auc"), "test_pr_auc": c.get("pr_auc"),
                            "test_prevalence": c.get("prevalence"), "signals": int((ste >= thr).sum()),
                            "precision": c.get("precision"), "fit_s": round(time.time() - t0, 2)})
                d = a.diagnostics()
                if "best_iteration" in d:
                    row["best_iteration"] = d["best_iteration"]
            last_adapter[role] = (a, calibrated, cal_kind)
        oos_idx.append(te)
        oos_win.append(np.full(len(te), wi))
        per_window.append(row)
        if wi % max(1, len(wins) // 20) == 0 or wi == len(wins) - 1:
            log(f"[rolling] window {wi + 1}/{len(wins)} {pd.Timestamp(w['test_lo'], unit='ms', tz='UTC'):%Y-%m-%d %H:%M} "
                f"[{w['segment']}] train={len(tr):,} pos={int(y[tr].sum())} test={len(te):,} pos={int(y[te].sum())} "
                f"AUC={_f(row.get('test_auc'))} thr={row.get('threshold', float('nan')):.4f}")
    if not oos_idx:
        raise ValueError("no rolling window could be trained (too few rows/positives); use a longer period or training window")
    idx = np.concatenate(oos_idx)
    win = np.concatenate(oos_win)
    seg = np.array([wins[k]["segment"] for k in win])
    preds = {r: np.concatenate(v) for r, v in oos.items()}
    thrs = {r: np.concatenate(v) for r, v in oos_thr.items()}
    preds["baseline_last_label"] = persist_all[idx]
    thrs["baseline_last_label"] = np.full(len(idx), 0.5)
    # ---------------- metadata of the last fitted window (artifacts / history / importance)
    rdir = C.RUNS_DIR / eid
    for role, (a, calibrated, cal_kind) in last_adapter.items():
        a.save(rdir / role)
        imp = a.feature_importance()
        mtype = dict((r, m) for r, m, _ in roles)[role]
        model_meta[role] = {"type": mtype, "params": dict((r, p) for r, _, p in roles)[role], "fit_seconds": round(t_fit_total, 2) if role == "model" else None,
                            "calibrated_probability": bool(calibrated), "calibration": cal_kind, "history": a.history,
                            "diagnostics": a.diagnostics(), "importance": dict(sorted(imp.items(), key=lambda kv: -kv[1])[:40]) if imp else None,
                            "resumable": False, "device": device if role == "model" else "cpu",
                            "note": "artifacts, history and importance are from the LAST rolling window"}
    model_meta["baseline_last_label"] = {"type": "persistence", "params": {}, "fit_seconds": 0, "calibrated_probability": False,
                                         "calibration": "none", "history": [], "diagnostics": {
                                             "rule": "label of the most recent sample whose (t_j, t_j+H] window has fully elapsed by t"},
                                         "importance": None, "resumable": False, "device": "cpu"}
    # ---------------- pooled classification
    check()
    progress(0.72, "pooled metrics")
    ts = pd.to_datetime(t[idx], unit="ms", utc=True)
    regime = _regime(X, idx, wins, win, t)
    session = np.where(X["us_session"].to_numpy()[idx] > 0, "US cash session", "outside US session") if "us_session" in X.columns else np.full(len(idx), "n/a")
    parts_map = {"val": seg == "dev", "test": seg == "holdout"}
    cls = {}
    for role in preds:
        is_prob = model_meta[role]["calibrated_probability"]
        cls[role] = {}
        ys, ps = (np.concatenate(ins[role][0]), np.concatenate(ins[role][1])) if role in ins else (None, None)
        if ys is not None:
            cls[role]["train"] = MT.classification(ys, ps, float(np.quantile(ps, 1 - cfg.backtest.top_quantile)), is_prob)
            cls[role]["train"].update({"curves": MT.curves(ys, ps), "calibration": MT.calibration_table(ys, ps), "thresholds": [],
                                       "by_day": [], "by_week": [], "by_regime": [], "by_session": []})
        else:
            cls[role]["train"] = {"n": 0, "undefined": "persistence baseline has no training fit"}
        for n, m in parts_map.items():
            yy, pp, th = y[idx][m], preds[role][m], thrs[role][m]
            c = MT.classification(yy, pp, th, is_prob)
            c["threshold_note"] = "per-window thresholds (median shown)"
            c["curves"] = MT.curves(yy, pp)
            c["calibration"] = MT.calibration_table(yy, pp)
            c["thresholds"] = MT.threshold_table(yy, pp)
            c["by_day"] = MT.by_group(yy, pp, ts[m].strftime("%Y-%m-%d").to_numpy(), th, is_prob)
            c["by_week"] = MT.by_group(yy, pp, ts[m].strftime("%G-W%V").to_numpy(), th, is_prob)
            c["by_regime"] = MT.by_group(yy, pp, regime[m], th, is_prob)
            c["by_session"] = MT.by_group(yy, pp, session[m], th, is_prob)
            cls[role][n] = c
        log(f"[metrics] {role} (pooled OOS): " + "  ".join(
            f"{lab} AUC={_f(cls[role][n].get('roc_auc'))} PR-AUC={_f(cls[role][n].get('pr_auc'))} prec={_f(cls[role][n].get('precision'))}"
            for n, lab in (("val", "dev"), ("test", "holdout"))))
    # ---------------- backtests: per test block, trades never cross a block end
    check()
    progress(0.8, "backtest")
    btc = cfg.resolved_backtest()
    stale_ms = cfg.dataset.quality.stale_s * 1000
    books = BookCache(man)
    max_span = int(btc["time_exit_s"] * 1000 + btc["latency_entry_ms"] + btc["latency_exit_ms"]) + 120_000

    def bt_segment(role, segname, variants: dict, scores=None):
        states = {k: BT.new_state() for k in variants}
        m_seg = seg == segname
        for wk in np.unique(win[m_seg]):
            check()
            m = m_seg & (win == wk)
            w = wins[wk]
            sc = (scores if scores is not None else preds[role])[m]
            thr_w = float(thrs[role][m][0]) if scores is None else 0.5
            if not any((sc >= (thr_w if v[0] is None else v[0])).any() for v in variants.values()):
                continue
            book = books.range(w["test_lo"] - 600_000, min(w["test_hi"], e_ms) + max_span)
            for k, (thr_override, c) in variants.items():
                BT.run(book, t[idx][m], sc, data["bid"][idx][m], thr_w if thr_override is None else thr_override, c,
                       w["test_hi"], stale_ms, states[k], sig_side=np.ones(int(m.sum()), np.int8) if long else None,
                       sig_ask=data["ask"][idx][m])
        return {k: BT.finish(v) for k, v in states.items()}

    seg_bounds = {"val": (wins[0]["test_lo"], h0 if h0 else e_ms), "test": (h0, e_ms) if h0 else (None, None)}
    segnames = {"val": "dev", "test": "holdout"}
    bt, trades_out = {}, {}
    for role in preds:
        if role == "baseline_dummy":
            continue
        bt[role] = {}
        for n, sn in segnames.items():
            if not (seg == sn).any():
                continue
            r = bt_segment(role, sn, {"base": (None, btc)})["base"]
            p0, p1 = seg_bounds[n]
            bt[role][n] = {"summary": BT.summarize(r["trades"], p0, p1), "skipped": r["skipped"], "candidates": r["candidates"],
                           "equity": BT.equity_curve(r["trades"])}
            trades_out[(role, n)] = r["trades"]
            s = bt[role][n]["summary"]
            log(f"[backtest] {role} {sn}: trades={s['trades']} gross={s.get('gross', 0):.2f} fees={s.get('fees', 0):.2f} "
                f"net={s.get('net', 0):.2f} USD avg={_f(s.get('avg_ret_bps'))} bps")
    control = {}
    for n, sn in segnames.items():
        m = seg == sn
        if not m.any():
            continue
        k = int((preds["model"][m] >= thrs["model"][m]).sum())
        if k:
            rs = np.zeros(len(idx))
            pos = np.flatnonzero(m)
            rs[rng.choice(pos, k, replace=False)] = 1.0
            r = bt_segment("model", sn, {"r": (0.5, btc)}, scores=rs)["r"]
            control[n] = BT.summarize(r["trades"], *seg_bounds[n])
    sens = {}
    if cfg.sensitivity:
        check()
        progress(0.88, "sensitivity")
        variants = {}
        for fee in (0.0, 0.45, 0.9, 1.8, 4.5):
            variants[f"fee_bps={fee}"] = (None, {**btc, "fees": {**btc["fees"], "taker_bps": fee}})
        for sl in (0.0, 0.5, 1.0, 2.0):
            variants[f"extra_slip_bps={sl}"] = (None, {**btc, "extra_slippage_bps": sl})
        for lat in (0, 250, 1000, 2000, 5000):
            variants[f"latency_ms={lat}"] = (None, {**btc, "latency_entry_ms": lat, "latency_exit_ms": lat})
        for xf in ("market", "limit"):
            if btc.get("exit_fill", "market") != xf:
                variants[f"exit_fill={xf}"] = (None, {**btc, "exit_fill": xf})
        for n, sn in segnames.items():
            if not (seg == sn).any():
                continue
            rr = bt_segment("model", sn, variants)
            sens[n] = []
            for kname, r in rr.items():
                s = BT.summarize(r["trades"], *seg_bounds[n])
                sens[n].append({"variant": kname, "trades": s["trades"], "net": s.get("net", 0.0), "gross": s.get("gross", 0.0),
                                "avg_ret_bps": s.get("avg_ret_bps"), "win_rate": s.get("win_rate")})
    # ---------------- outputs
    pdf = pd.DataFrame({"t": t[idx], "window": win, "segment": seg, "y": y[idx], "bid": data["bid"][idx], "ask": data["ask"][idx],
                        "fwd_drop_bps": data["fwd_drop_bps"][idx], "fwd_rise_bps": data["fwd_rise_bps"][idx], "regime": regime})
    for role, p in preds.items():
        pdf[f"score_{role}"] = p
        pdf[f"threshold_{role}"] = thrs[role]
    pdf.to_parquet(rdir / "predictions.parquet", index=False)
    for (role, n), df in trades_out.items():
        if len(df):
            df.to_parquet(rdir / f"trades_{role}_{n}.parquet", index=False)
    for r in per_window:
        for k in ("train_start", "inner_val_start", "test_start", "test_end"):
            r[k + "_utc"] = pd.Timestamp(r[k], unit="ms", tz="UTC").isoformat()
    dev_rows, ho_rows = int((seg == "dev").sum()), int((seg == "holdout").sum())
    partitions = [
        {"name": "train", "start_ms": s_ms, "end_ms": wins[0]["test_lo"], "start": _iso(s_ms), "end": _iso(wins[0]["test_lo"]),
         "rows": next((r["train_rows"] + r["val_rows"] for r in per_window if "skipped" not in r), 0), "positives": None, "purged": None,
         "note": "first training window (later windows roll forward)"},
        {"name": "val", "start_ms": wins[0]["test_lo"], "end_ms": h0 or e_ms, "start": _iso(wins[0]["test_lo"]), "end": _iso(h0 or e_ms),
         "rows": dev_rows, "positives": int(y[idx][seg == "dev"].sum()), "purged": 0, "note": "development OOS (pooled test blocks)"},
        {"name": "test", "start_ms": h0 or e_ms, "end_ms": e_ms, "start": _iso(h0 or e_ms), "end": _iso(e_ms), "rows": ho_rows,
         "positives": int(y[idx][seg == "holdout"].sum()), "purged": 0, "note": "final holdout OOS (pooled test blocks)"}]
    stab = [r for r in per_window if r.get("test_auc") is not None]
    aucs = np.array([r["test_auc"] for r in stab]) if stab else np.array([])
    rolling_info = {
        "windows": per_window, "n_windows": len(wins), "n_trained": int(sum("skipped" not in r for r in per_window)),
        "train_s": sp.roll_train_s, "test_s": sp.roll_test_s, "scheme": sp.roll_scheme, "inner_val_frac": sp.roll_inner_val_frac,
        "gap_s": (H_ms + emb_ms) // 1000, "holdout_start": _iso(h0) if h0 else None,
        "auc_windows_above_half": int((aucs > 0.5).sum()), "auc_windows_defined": int(len(aucs)),
        "auc_median": float(np.median(aucs)) if len(aucs) else None,
        "fixes": ["purge gap of H + embargo between every training/inner-validation label window and the next stage",
                  "test block >= H, non-overlapping, step = one block",
                  "chronological purged inner validation (no shuffled KFold)",
                  "metrics pooled over all out-of-sample predictions; per-window metrics are diagnostics only",
                  "dummy, logistic and last-observable-label persistence baselines on the same windows",
                  "learned preprocessing refit inside each window on its training rows",
                  "final holdout segment reported separately; trades never cross a test block"]}
    return {"preds": preds, "thrs": thrs, "idx": idx, "cls": cls, "bt": bt, "control": control, "sens": sens,
            "model_meta": model_meta, "partitions": partitions, "rolling": rolling_info, "seq_info": seq_info,
            "thresholds": {r: float(np.median(v)) for r, v in thrs.items()},
            "threshold_info": {"mode": cfg.backtest.threshold_mode if cfg.backtest.threshold_mode == "fixed" else "val_top_quantile",
                               "per_window": True, "note": "threshold refit in every window from its inner-validation scores"},
            "holdout_range": (h0, e_ms) if h0 else None, "regime": regime}


def check_bool(check):
    def f():
        try:
            check()
            return False
        except Exception:
            return True
    return f


def _regime(X, idx, wins, win, t):
    rv_col = next((c for c in (f"rv_bps_w{w}" for w in (300, 600, 120, 60, 900, 1200, 30)) if c in X.columns), None)
    if not rv_col:
        return np.full(len(idx), "n/a")
    rv = X[rv_col].to_numpy()
    out = np.empty(len(idx), dtype=object)
    # tercile cut-offs from the FIRST training window only (fixed, past-only)
    w0 = wins[0]
    m0 = (t >= w0["train_lo"]) & (t < w0["inner"])
    q1, q2 = np.nanquantile(rv[m0], [1 / 3, 2 / 3]) if m0.any() else np.nanquantile(rv, [1 / 3, 2 / 3])
    r = rv[idx]
    out[:] = np.where(r <= q1, "low_vol", np.where(r <= q2, "mid_vol", "high_vol"))
    return out


def _iso(ms):
    return pd.Timestamp(int(ms), unit="ms", tz="UTC").isoformat()


def _f(v, d=4):
    return "n/a" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{d}f}"
