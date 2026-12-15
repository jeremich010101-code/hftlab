"""Fall + rise models and their combination (label.side == "both").

Two binary models are trained on identical rows and splits (fixed purged split, or every rolling window):
  fall model: P(best ask in (t, t+H] < bid_t * (1 - d))   -> short opportunity
  rise model: P(best bid in (t, t+H] > ask_t * (1 + d))   -> long opportunity
Both labels share every validity rule, so they are always defined on the same rows.

Why a combination needs care: both targets are hit far more often in volatile periods, so a fall model and a
rise model mostly agree on WHEN something will happen, not on WHICH way (earlier xyz:SP500 study, 2026-11-03).
The direction diagnostics here measure that directly:
  * both-fire rate: share of rows where both models are above their thresholds;
  * label overlap: share of rows where both targets were actually hit;
  * direction AUC: among rows where exactly ONE target was hit, AUC of logit(p_fall) - logit(p_rise) for "it
    was the fall". 0.5 = no direction skill, regardless of how good each model's own AUC looks.

Combination rules (trading policy; thresholds from validation / inner validation only):
  exclusive : short if fall fires and rise does not; long if rise fires and fall does not; skip if both.
  difference: d = logit(p_fall) - logit(p_rise); short if d >= its upper validation quantile, long if
              d <= its lower quantile; optional gate: max(p_fall, p_rise) above a validation quantile.
  stronger  : if both fire, take the side whose score is further above its own threshold, measured as the
              fraction of validation scores it exceeds (so the two models' scales are comparable).
Signals are executed by one backtest with a shared position limit (default: one position at a time).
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
from .models import make_adapter, resource_warnings, validate_params

EPS = 1e-6
SIDES = ("fall", "rise")


def logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


# ------------------------------------------------------------------------- combination
def fit_rule(sv_fall: np.ndarray, sv_rise: np.ndarray, cc: C.CombineConfig) -> dict:
    """Thresholds for the combination rule from VALIDATION scores only."""
    q = 1 - cc.top_quantile
    r = {"rule": cc.rule, "thr_fall": float(np.quantile(sv_fall, q)), "thr_rise": float(np.quantile(sv_rise, q)),
         "val_fall_sorted": np.sort(sv_fall), "val_rise_sorted": np.sort(sv_rise)}
    if cc.rule == "difference":
        dv = logit(sv_fall) - logit(sv_rise)
        r["d_hi"] = float(np.quantile(dv, q))
        r["d_lo"] = float(np.quantile(dv, cc.top_quantile))
        mx = np.maximum(sv_fall, sv_rise)
        r["gate"] = float(np.quantile(mx, cc.vol_gate_quantile)) if cc.vol_gate_quantile > 0 else -np.inf
    return r


def apply_rule(p_fall: np.ndarray, p_rise: np.ndarray, r: dict, cc: C.CombineConfig) -> tuple[np.ndarray, np.ndarray]:
    """Returns (side, strength): side -1 short, +1 long, 0 none; strength for ordering/diagnostics."""
    ff = p_fall >= r["thr_fall"]
    rf = p_rise >= r["thr_rise"]
    side = np.zeros(len(p_fall), np.int8)
    if r["rule"] == "exclusive":
        side[ff & ~rf] = -1
        side[rf & ~ff] = 1
        strength = np.maximum(p_fall, p_rise)
    elif r["rule"] == "difference":
        d = logit(p_fall) - logit(p_rise)
        gate = np.maximum(p_fall, p_rise) >= r["gate"]
        side[(d >= r["d_hi"]) & gate] = -1
        side[(d <= r["d_lo"]) & gate] = 1
        strength = np.abs(d)
    else:  # stronger
        uf = np.searchsorted(r["val_fall_sorted"], p_fall, side="right") / max(len(r["val_fall_sorted"]), 1)
        ur = np.searchsorted(r["val_rise_sorted"], p_rise, side="right") / max(len(r["val_rise_sorted"]), 1)
        side[ff & ~rf] = -1
        side[rf & ~ff] = 1
        both = ff & rf
        side[both & (uf > ur)] = -1
        side[both & (ur > uf)] = 1
        strength = np.maximum(uf, ur)
    if cc.sides == "short_only":
        side[side > 0] = 0
    elif cc.sides == "long_only":
        side[side < 0] = 0
    return side, strength


def direction_diagnostics(y_fall, y_rise, p_fall, p_rise, thr_fall, thr_rise) -> dict:
    y_fall, y_rise = np.asarray(y_fall, int), np.asarray(y_rise, int)
    ff, rf = p_fall >= thr_fall, p_rise >= thr_rise
    one = (y_fall + y_rise) == 1
    out = {"n": int(len(y_fall)), "prev_fall": float(y_fall.mean()) if len(y_fall) else None,
           "prev_rise": float(y_rise.mean()) if len(y_rise) else None,
           "both_hit_rate": float((y_fall & y_rise).mean()) if len(y_fall) else None,
           "fall_fire_rate": float(ff.mean()) if len(ff) else None, "rise_fire_rate": float(rf.mean()) if len(rf) else None,
           "both_fire_rate": float((ff & rf).mean()) if len(ff) else None,
           "both_fire_share_of_fires": float((ff & rf).sum() / max((ff | rf).sum(), 1)),
           "score_corr": float(np.corrcoef(p_fall, p_rise)[0, 1]) if len(p_fall) > 2 and np.std(p_fall) > 0 and np.std(p_rise) > 0 else None,
           "one_side_rows": int(one.sum())}
    if one.sum() > 10 and 0 < y_fall[one].sum() < one.sum():
        from sklearn.metrics import roc_auc_score
        d = logit(p_fall) - logit(p_rise)
        out["direction_auc"] = float(roc_auc_score(y_fall[one], d[one]))
    else:
        out["direction_auc"] = None
    # precision of exclusive signals on their own side
    xs, xl = ff & ~rf, rf & ~ff
    out["exclusive_short_precision"] = float(y_fall[xs].mean()) if xs.any() else None
    out["exclusive_long_precision"] = float(y_rise[xl].mean()) if xl.any() else None
    out["exclusive_short_wrong_side_rate"] = float(y_rise[xs].mean()) if xs.any() else None
    out["exclusive_long_wrong_side_rate"] = float(y_fall[xl].mean()) if xl.any() else None
    return out


# ------------------------------------------------------------------------- fitting helpers
def _fit_predict(mtype, prm, seed, dev, X, y, tr, va, pred_idx, t, seq_bind, log, should_cancel, cal_kind, rdir=None, resume=False):
    """Fit on tr, early-stop on va, return calibrated(?) scores for pred_idx plus metadata."""
    from .experiment import Calibrator
    a = make_adapter(mtype, prm, seed, dev)
    a.feature_names = list(X.columns)
    kw = {}
    if mtype in C.TORCH_MODELS and rdir is not None:
        a.ckpt_dir, a.resume = rdir, resume
    if getattr(a, "uses_sequences", False):
        seq_bind(a)
        kw = {"t": t[tr], "tv": t[va]}
    t0 = time.time()
    a.fit(X.values[tr], y[tr], X.values[va], y[va], log=log, should_cancel=should_cancel, **kw)
    fit_s = time.time() - t0
    pred = (lambda ii: a.predict_score(X.values[ii], t[ii])) if getattr(a, "uses_sequences", False) else (lambda ii: a.predict_score(X.values[ii]))
    sv = pred(va)
    sp = pred(pred_idx)
    calibrated = a.calibrated
    if mtype == "svc" and cal_kind == "none":
        cal_kind = "platt"
    if cal_kind != "none" and 0 < y[va].sum() < len(va):
        cal = Calibrator(cal_kind).fit(sv, y[va])
        sv, sp = cal(sv), cal(sp)
        calibrated = True
    return a, sv, sp, {"fit_seconds": round(fit_s, 2), "calibrated_probability": bool(calibrated), "calibration": cal_kind}


def _meta(a, mtype, prm, extra, dev):
    imp = a.feature_importance()
    return {"type": mtype, "params": prm, "history": a.history, "diagnostics": a.diagnostics(),
            "importance": dict(sorted(imp.items(), key=lambda kv: -kv[1])[:40]) if imp else None,
            "resumable": a.resumable, "device": dev} | extra


# ------------------------------------------------------------------------- main entry
def run_both(cfg: C.ExperimentConfig, man: dict, data: dict, eid: str, log, progress, check, warnings: list,
             device: str, params: dict, resume: bool = False) -> dict:
    """Returns the pieces `experiment._finalize` needs, for both fixed and rolling splits."""
    from .experiment import _f
    X, t = data["X"], data["t"]
    ys = {"fall": data["y_fall"], "rise": data["y_rise"]}
    rdir = C.RUNS_DIR / eid
    s_ms, e_ms = man["period"]["start_ms"], man["period"]["end_ms"]
    H_ms, emb_ms = cfg.label.horizon_s * 1000, cfg.split.embargo_s * 1000
    cc = cfg.combine
    cal_kind = cfg.model.calibration
    rng = np.random.default_rng(cfg.model.seed)
    grid = D.load_sequence_grid(man) if cfg.model.type in C.SEQUENCE_MODELS else None
    if grid is not None:
        from .nets import SEQ_CHANNELS
        g_t, g_v, g_m = grid["t"].to_numpy(), grid.select(SEQ_CHANNELS).to_numpy(), grid["mask"].to_numpy()
    seq_info = {}

    def binder(fit_end):
        def bind(a):
            L = a.bind_sequences(g_t, g_v, g_m, cfg.lookback_s, man["seq_resolution_s"], fit_end)
            seq_info.update({"seq_len": L, "resolution_s": man["seq_resolution_s"] * params["seq_stride"],
                             "base_resolution_s": man["seq_resolution_s"], "channels": g_v.shape[1] + 1,
                             "approx_batch_mb": round(params["batch_size"] * L * (g_v.shape[1] + 1) * 4 / 2**20, 1)})
        return bind

    # ------------------------------------------------------------ build (window -> train/val/test idx) list
    if cfg.split.mode == "rolling":
        from .splits import rolling_layout, window_indices
        wins, h0 = rolling_layout(s_ms, e_ms, cfg.split, H_ms, emb_ms)
        if len(wins) > cfg.split.max_windows:
            raise ValueError(f"rolling layout has {len(wins)} windows (> max_windows {cfg.split.max_windows})")
        plan = []
        for w in wins:
            tr, va, te = window_indices(t, w, H_ms, emb_ms)
            plan.append({"w": w, "tr": tr, "va": va, "te": te, "seg": w["segment"], "fit_end": w["inner"]})
        log(f"[both] rolling: {len(wins)} windows, 2 models per window ({cfg.model.type} fall + rise)")
    else:
        from .splits import assign, boundaries
        parts = boundaries(s_ms, e_ms, cfg.split)
        part, purged = assign(t, parts, H_ms, emb_ms)
        idx = {p.name: np.flatnonzero(part == p.name) for p in parts}
        h0 = None
        # one "window": train -> val (selection), predict val and test; seg labels for reporting
        plan = [{"w": None, "tr": idx["train"], "va": idx["val"], "te": np.r_[idx["val"], idx["test"]],
                 "seg_arr": np.r_[np.full(len(idx["val"]), "dev", object), np.full(len(idx["test"]), "holdout", object)],
                 "fit_end": parts[0].end, "train_only": idx["train"]}]
        for p in parts:
            log(f"[split] {p.name}: {p.as_dict()['start']} .. {p.as_dict()['end']} rows={len(idx[p.name]):,} "
                f"fall+={int(ys['fall'][idx[p.name]].sum()):,} rise+={int(ys['rise'][idx[p.name]].sum()):,} purged={purged[p.name]:,}")
    # ------------------------------------------------------------ fit / predict
    pooled = {"idx": [], "seg": [], "win": [], "p_fall": [], "p_rise": [], "side": [], "strength": [], "thr_fall": [], "thr_rise": []}
    per_window, metas, last = [], {}, {}
    ins = {s: ([], []) for s in SIDES}
    warned = set()
    for wi, pw in enumerate(plan):
        check()
        progress(0.08 + 0.6 * wi / len(plan), f"window {wi + 1}/{len(plan)}" if len(plan) > 1 else "fit fall + rise")
        tr, va, te = pw["tr"], pw["va"], pw["te"]
        row = {"window": wi, "train_rows": int(len(tr)), "val_rows": int(len(va)), "test_rows": int(len(te))}
        if pw["w"] is not None:
            row |= {"segment": pw["seg"], "train_start": pw["w"]["train_lo"], "test_start": pw["w"]["test_lo"], "test_end": pw["w"]["test_hi"]}
        bad = [s for s in SIDES if ys[s][tr].sum() < 5 or ys[s][va].sum() < 1]
        if len(te) == 0 or len(tr) < 200 or len(va) < 50 or bad:
            row["skipped"] = f"too few rows/positives ({', '.join(bad) or 'rows'})"
            per_window.append(row)
            if pw["w"] is None:
                raise ValueError(f"cannot train: {row['skipped']}. Use a longer period or a smaller target distance.")
            log(f"[both] window {wi}: skipped ({row['skipped']})")
            continue
        if cfg.model.max_train_rows and len(tr) > cfg.model.max_train_rows:
            tr = np.sort(rng.choice(tr, cfg.model.max_train_rows, replace=False))
        sv, sp = {}, {}
        for si, side in enumerate(SIDES):
            y = ys[side]
            for msg in resource_warnings(cfg.model.type, params, len(tr), seq_info.get("seq_len"), device):
                if msg not in warned:
                    warned.add(msg)
                    warnings.append(msg)
            quiet = log if wi == 0 else (lambda *_: None)
            if wi == 0:
                log(f"[both] fitting {side} model ({cfg.model.type}) on {len(tr):,} rows, {int(y[tr].sum()):,} positives")
            try:
                a, sv[side], sp[side], extra = _fit_predict(
                    cfg.model.type, params, cfg.model.seed + wi + (1000 if side == "rise" else 0), device, X, y, tr, va, te, t,
                    binder(pw["fit_end"]) if grid is not None else None, quiet, _cancel_flag(check), cal_kind,
                    rdir=(rdir / side) if len(plan) == 1 else None, resume=resume)
            except KeyboardInterrupt:
                raise
            last[side] = (a, extra)
            ii = (pw.get("train_only") if pw.get("train_only") is not None else tr)
            ii = ii if len(ii) <= 20000 else np.sort(rng.choice(ii, 20000, replace=False))
            ins[side][0].append(y[ii])
            pr = (a.predict_score(X.values[ii], t[ii]) if getattr(a, "uses_sequences", False) else a.predict_score(X.values[ii]))
            ins[side][1].append(pr if extra["calibration"] == "none" else _recal(sv[side], y[va], pr, extra["calibration"]))
        rule = fit_rule(sv["fall"], sv["rise"], cc)
        side_arr, strength = apply_rule(sp["fall"], sp["rise"], rule, cc)
        pooled["idx"].append(te)
        pooled["seg"].append(pw["seg_arr"] if "seg_arr" in pw else np.full(len(te), pw["seg"], object))
        pooled["win"].append(np.full(len(te), wi))
        pooled["p_fall"].append(sp["fall"])
        pooled["p_rise"].append(sp["rise"])
        pooled["side"].append(side_arr)
        pooled["strength"].append(strength)
        pooled["thr_fall"].append(np.full(len(te), rule["thr_fall"]))
        pooled["thr_rise"].append(np.full(len(te), rule["thr_rise"]))
        dd = direction_diagnostics(ys["fall"][te], ys["rise"][te], sp["fall"], sp["rise"], rule["thr_fall"], rule["thr_rise"])
        row |= {"thr_fall": rule["thr_fall"], "thr_rise": rule["thr_rise"], "shorts": int((side_arr < 0).sum()),
                "longs": int((side_arr > 0).sum()), "direction_auc": dd["direction_auc"], "both_fire_rate": dd["both_fire_rate"],
                "test_prev_fall": dd["prev_fall"], "test_prev_rise": dd["prev_rise"]}
        per_window.append(row)
        if len(plan) > 1 and (wi % max(1, len(plan) // 20) == 0 or wi == len(plan) - 1):
            log(f"[both] window {wi + 1}/{len(plan)} [{pw['seg']}] shorts={row['shorts']} longs={row['longs']} "
                f"both-fire={_f(dd['both_fire_rate'])} dirAUC={_f(dd['direction_auc'])}")
    if not pooled["idx"]:
        raise ValueError("no window could be trained (too few rows/positives)")
    P = {k: np.concatenate(v) for k, v in pooled.items()}
    idx_all, seg = P["idx"], P["seg"]
    for side in SIDES:
        a, extra = last[side]
        a.save(rdir / f"model_{side}")
        metas[f"model_{side}"] = _meta(a, cfg.model.type, params, extra, device) | (
            {"note": "artifacts, history and importance are from the LAST rolling window"} if len(plan) > 1 else {})
    # ------------------------------------------------------------ classification (per side), pooled OOS
    check()
    progress(0.72, "metrics")
    ts = pd.to_datetime(t[idx_all], unit="ms", utc=True)
    cls = {}
    for side in SIDES:
        role = f"model_{side}"
        y, p = ys[side][idx_all], P[f"p_{side}"]
        thr = P[f"thr_{side}"]
        is_prob = metas[role]["calibrated_probability"]
        cls[role] = {}
        yi, pi = np.concatenate(ins[side][0]), np.concatenate(ins[side][1])
        cls[role]["train"] = MT.classification(yi, pi, float(np.quantile(pi, 1 - cc.top_quantile)), is_prob)
        cls[role]["train"].update({"curves": MT.curves(yi, pi), "calibration": MT.calibration_table(yi, pi), "thresholds": [],
                                   "by_day": [], "by_week": [], "by_regime": [], "by_session": []})
        for n, sn in (("val", "dev"), ("test", "holdout")):
            m = seg == sn
            c = MT.classification(y[m], p[m], thr[m], is_prob)
            c.update({"curves": MT.curves(y[m], p[m]), "calibration": MT.calibration_table(y[m], p[m]),
                      "thresholds": MT.threshold_table(y[m], p[m]),
                      "by_day": MT.by_group(y[m], p[m], ts[m].strftime("%Y-%m-%d").to_numpy(), thr[m], is_prob),
                      "by_week": MT.by_group(y[m], p[m], ts[m].strftime("%G-W%V").to_numpy(), thr[m], is_prob),
                      "by_regime": [], "by_session": []})
            cls[role][n] = c
        log(f"[metrics] {side}: dev AUC={_f(cls[role]['val'].get('roc_auc'))} PR-AUC={_f(cls[role]['val'].get('pr_auc'))}  "
            f"holdout AUC={_f(cls[role]['test'].get('roc_auc'))} PR-AUC={_f(cls[role]['test'].get('pr_auc'))}")
    # alias so reports / experiment table keep working: "model" = the fall model
    cls["model"] = cls["model_fall"]
    metas["model"] = metas["model_fall"]
    diag = {}
    for n, sn in (("val", "dev"), ("test", "holdout")):
        m = seg == sn
        diag[n] = direction_diagnostics(ys["fall"][idx_all][m], ys["rise"][idx_all][m], P["p_fall"][m], P["p_rise"][m],
                                        P["thr_fall"][m], P["thr_rise"][m])
        diag[n]["combined_shorts"] = int((P["side"][m] < 0).sum())
        diag[n]["combined_longs"] = int((P["side"][m] > 0).sum())
        log(f"[direction] {sn}: both-hit={_f(diag[n]['both_hit_rate'])} both-fire={_f(diag[n]['both_fire_rate'])} "
            f"(share of fires {_f(diag[n]['both_fire_share_of_fires'])}) score corr={_f(diag[n]['score_corr'])} "
            f"direction AUC={_f(diag[n]['direction_auc'])} on {diag[n]['one_side_rows']:,} one-sided rows")
    # ------------------------------------------------------------ backtests: fall-only, rise-only, combined
    check()
    progress(0.8, "backtest")
    btc = cfg.resolved_backtest()
    stale_ms = cfg.dataset.quality.stale_s * 1000
    seg_bounds = {"dev": (int(t[idx_all][seg == "dev"].min()) if (seg == "dev").any() else s_ms, h0 or _seg_end(plan, t, seg, idx_all)),
                  "holdout": (h0 or _seg_end(plan, t, seg, idx_all), e_ms)}
    if cfg.split.mode != "rolling":
        seg_bounds = {"dev": (parts[1].start, parts[1].end), "holdout": (parts[2].start, parts[2].end)}

    @lru_cache(maxsize=8)
    def book_loader(t0, t1):
        return D.load_book_window(man, t0, t1)

    def bt_run(sn, sides_arr, variants):
        """Signals: rows with sides_arr != 0; score 1 = take. Block ends: rolling = window test end; fixed = partition end."""
        m_seg = seg == sn
        states = {k: BT.new_state() for k in variants}
        blocks = np.unique(P["win"][m_seg])
        for wk in blocks:
            check()
            m = m_seg & (P["win"] == wk) & (sides_arr != 0)
            if not m.any():
                continue
            if plan[wk]["w"] is not None:
                end = plan[wk]["w"]["test_hi"]
            else:
                end = seg_bounds[sn][1]
            rows = idx_all[m]
            tt = t[rows]
            day = 86_400_000
            for d0 in np.unique(tt // day):
                mm = (tt // day) == d0
                lo, hi = int(d0 * day), int(d0 * day + day)
                max_span = int(btc["time_exit_s"] * 1000 + btc["latency_entry_ms"] + btc["latency_exit_ms"]) + 120_000
                book = book_loader(max(lo - 600_000, s_ms - 600_000), min(hi + max_span, e_ms + 120_000))
                for k, c in variants.items():
                    BT.run(book, tt[mm], np.ones(int(mm.sum())), data["bid"][rows][mm], 0.5, c, end, stale_ms, states[k],
                           sig_side=sides_arr[m][mm], sig_ask=data["ask"][rows][mm])
        return {k: BT.finish(v) for k, v in states.items()}

    fall_only = np.where(P["p_fall"] >= P["thr_fall"], -1, 0).astype(np.int8)
    rise_only = np.where(P["p_rise"] >= P["thr_rise"], 1, 0).astype(np.int8)
    strategies = {"combined": P["side"], "fall_only_short": fall_only, "rise_only_long": rise_only}
    bt, trades_out = {}, {}
    for name, arr in strategies.items():
        bt[name] = {}
        for n, sn in (("val", "dev"), ("test", "holdout")):
            if not (seg == sn).any():
                continue
            r = bt_run(sn, arr, {"base": btc})["base"]
            bt[name][n] = {"summary": BT.summarize(r["trades"], *seg_bounds[sn]), "skipped": r["skipped"], "candidates": r["candidates"],
                           "equity": BT.equity_curve(r["trades"])}
            trades_out[(name, n)] = r["trades"]
            s = bt[name][n]["summary"]
            bs = s.get("by_side") or {}
            log(f"[backtest] {name} {sn}: trades={s['trades']} (short {bs.get('short', {}).get('trades', 0)}, "
                f"long {bs.get('long', {}).get('trades', 0)}) gross={s.get('gross', 0):.2f} fees={s.get('fees', 0):.2f} "
                f"net={s.get('net', 0):.2f} USD avg={_f(s.get('avg_ret_bps'))} bps")
    bt["model"] = bt["combined"]
    # random-direction control: same signal times as "combined", side flipped at random
    control = {}
    for n, sn in (("val", "dev"), ("test", "holdout")):
        m = seg == sn
        if (P["side"][m] != 0).any():
            rs = P["side"].copy()
            nz = np.flatnonzero(m & (rs != 0))
            rs[nz] = rng.choice(np.array([-1, 1], np.int8), len(nz))
            rs[~m] = 0
            r = bt_run(sn, rs, {"r": btc})["r"]
            control[n] = BT.summarize(r["trades"], *seg_bounds[sn])
            control[n]["note"] = "same entry times as the combined signals, random direction"
    sens = {}
    if cfg.sensitivity:
        check()
        progress(0.88, "sensitivity")
        variants = {}
        for fee in (0.0, 0.45, 0.9, 1.8, 4.5):
            variants[f"fee_bps={fee}"] = {**btc, "fees": {**btc["fees"], "taker_bps": fee}}
        for sl in (0.0, 0.5, 1.0, 2.0):
            variants[f"extra_slip_bps={sl}"] = {**btc, "extra_slippage_bps": sl}
        for lat in (0, 250, 1000, 2000, 5000):
            variants[f"latency_ms={lat}"] = {**btc, "latency_entry_ms": lat, "latency_exit_ms": lat}
        for xf in ("market", "limit"):
            if btc.get("exit_fill", "market") != xf:
                variants[f"exit_fill={xf}"] = {**btc, "exit_fill": xf}
        for n, sn in (("val", "dev"), ("test", "holdout")):
            if not (seg == sn).any():
                continue
            rr = bt_run(sn, P["side"], variants)
            sens[n] = []
            for k, r in rr.items():
                s = BT.summarize(r["trades"], *seg_bounds[sn])
                sens[n].append({"variant": k, "trades": s["trades"], "net": s.get("net", 0.0), "gross": s.get("gross", 0.0),
                                "avg_ret_bps": s.get("avg_ret_bps"), "win_rate": s.get("win_rate")})
    # ------------------------------------------------------------ artifacts
    pdf = pd.DataFrame({"t": t[idx_all], "segment": seg, "window": P["win"], "y_fall": ys["fall"][idx_all], "y_rise": ys["rise"][idx_all],
                        "bid": data["bid"][idx_all], "ask": data["ask"][idx_all], "fwd_drop_bps": data["fwd_drop_bps"][idx_all],
                        "fwd_rise_bps": data["fwd_rise_bps"][idx_all], "score_fall": P["p_fall"], "score_rise": P["p_rise"],
                        "thr_fall": P["thr_fall"], "thr_rise": P["thr_rise"], "combined_side": P["side"]})
    pdf.to_parquet(rdir / "predictions.parquet", index=False)
    for (name, n), df in trades_out.items():
        if len(df):
            df.to_parquet(rdir / f"trades_{name}_{n}.parquet", index=False)
    # the report's trade charts read trades_model_*.parquet -> point them at the combined strategy
    for n in ("val", "test"):
        p = rdir / f"trades_combined_{n}.parquet"
        if p.exists():
            (rdir / f"trades_model_{n}.parquet").write_bytes(p.read_bytes())
    # partitions for the report
    if cfg.split.mode == "rolling":
        first = next((w for w in per_window if "skipped" not in w), per_window[0])
        partitions = [
            {"name": "train", "start_ms": s_ms, "end_ms": plan[0]["w"]["test_lo"], "start": _iso(s_ms), "end": _iso(plan[0]["w"]["test_lo"]),
             "rows": first.get("train_rows", 0) + first.get("val_rows", 0), "positives": None, "purged": None},
            {"name": "val", "start_ms": plan[0]["w"]["test_lo"], "end_ms": h0 or e_ms, "start": _iso(plan[0]["w"]["test_lo"]), "end": _iso(h0 or e_ms),
             "rows": int((seg == "dev").sum()), "positives": int(ys["fall"][idx_all][seg == "dev"].sum()), "purged": 0},
            {"name": "test", "start_ms": h0 or e_ms, "end_ms": e_ms, "start": _iso(h0 or e_ms), "end": _iso(e_ms),
             "rows": int((seg == "holdout").sum()), "positives": int(ys["fall"][idx_all][seg == "holdout"].sum()), "purged": 0}]
        for r in per_window:
            for k in ("train_start", "test_start", "test_end"):
                if k in r:
                    r[k + "_utc"] = _iso(r[k])
        rolling_info = {"windows": per_window, "n_windows": len(plan), "n_trained": int(sum("skipped" not in r for r in per_window)),
                        "train_s": cfg.split.roll_train_s, "test_s": cfg.split.roll_test_s, "scheme": cfg.split.roll_scheme,
                        "inner_val_frac": cfg.split.roll_inner_val_frac, "gap_s": (H_ms + emb_ms) // 1000,
                        "holdout_start": _iso(h0) if h0 else None,
                        "auc_windows_above_half": int(sum((w.get("direction_auc") or 0) > 0.5 for w in per_window)),
                        "auc_windows_defined": int(sum(w.get("direction_auc") is not None for w in per_window)),
                        "auc_median": None, "fixes": []}
        for w in per_window:   # the report's per-window chart reads test_auc -> show direction AUC there
            w["test_auc"] = w.get("direction_auc")
            w["test_prevalence"] = w.get("test_prev_fall")
            w["signals"] = (w.get("shorts") or 0) + (w.get("longs") or 0)
    else:
        partitions = [p.as_dict() | {"rows": int(len(idx[p.name])), "positives": int(ys["fall"][idx[p.name]].sum()), "purged": purged[p.name]}
                      for p in parts]
        rolling_info = None
    prev = {n: {"fall": float(ys["fall"][idx_all][seg == sn].mean()) if (seg == sn).any() else None,
                "rise": float(ys["rise"][idx_all][seg == sn].mean()) if (seg == sn).any() else None}
            for n, sn in (("val", "dev"), ("test", "holdout"))}
    test_range = (seg_bounds["holdout"][0], seg_bounds["holdout"][1])
    return {"cls": cls, "bt": bt, "control": control, "sens": sens, "model_meta": metas, "partitions": partitions,
            "rolling": rolling_info, "seq_info": seq_info, "direction": {"diagnostics": diag, "windows": per_window if len(plan) > 1 else [],
                                                                        "combine": cc.model_dump()},
            "thresholds": {"model_fall": float(np.median(P["thr_fall"])), "model_rise": float(np.median(P["thr_rise"])),
                           "model": float(np.median(P["thr_fall"]))},
            "threshold_info": {"mode": "val_top_quantile", "per_side": True, "rule": cc.rule,
                               "note": f"each side's threshold = top {cc.top_quantile:.0%} of its validation scores"
                                       + (" (refit every rolling window)" if len(plan) > 1 else "")},
            "prev": prev, "test_range": test_range}


def _recal(sv, yv, p, kind):
    from .experiment import Calibrator
    return Calibrator(kind).fit(sv, yv)(p) if 0 < yv.sum() < len(yv) else p


def _seg_end(plan, t, seg, idx_all):
    h = idx_all[seg == "holdout"]
    return int(t[h].min()) if len(h) else int(t[idx_all].max()) + 1


def _cancel_flag(check):
    def f():
        try:
            check()
            return False
        except Exception:
            return True
    return f


def _iso(ms):
    return pd.Timestamp(int(ms), unit="ms", tz="UTC").isoformat()
