"""End-to-end experiment: load prepared data -> purged chronological split -> fit model + baselines ->
classification metrics -> validation-only threshold choice -> backtests -> artifacts -> report.

Test-set discipline: everything that is selected (threshold, early-stopping round, calibration) uses
train/validation only. The test partition is scored once per experiment, and every evaluation of
the same test window is counted in the `test_access` table and shown in reports.
"""
from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
import traceback
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from . import backtest as BT
from . import config as C
from . import dataset as D
from . import metrics as MT
from . import store
from .models import HPARAMS, make_adapter, resolve_device, resource_warnings, validate_params
from .splits import assign, boundaries, walk_forward


class Cancelled(Exception):
    pass


def code_version() -> dict:
    v = {"hftlab": __import__("hftlab").__version__}
    try:
        v["git_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=C.ROOT, capture_output=True, text=True, timeout=5).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "hftlab"], cwd=C.ROOT, capture_output=True, text=True, timeout=5).stdout
        v["hftlab_uncommitted_changes"] = bool(dirty.strip())
    except Exception:
        v["git_commit"] = None
    return v


def environment(device: str) -> dict:
    import importlib.metadata as md
    import psutil
    pk = {}
    for p in ("numpy", "pandas", "polars", "pyarrow", "scikit-learn", "lightgbm", "xgboost", "torch"):
        try:
            pk[p] = md.version(p)
        except Exception:
            pk[p] = None
    env = {"python": sys.version.split()[0], "platform": platform.platform(), "cpu_count": psutil.cpu_count(),
           "ram_gb": round(psutil.virtual_memory().total / 2**30, 1), "packages": pk, "device": device}
    try:
        import torch
        if torch.cuda.is_available():
            env["gpu"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return env


def _subsample(idx: np.ndarray, y: np.ndarray, cap: int | None, seed: int) -> np.ndarray:
    """Chronologically spread subsample keeping all positives when possible."""
    if cap is None or len(idx) <= cap:
        return idx
    rng = np.random.default_rng(seed)
    pos = idx[y[idx] == 1]
    neg = idx[y[idx] == 0]
    k_pos = min(len(pos), cap // 2)
    sel = np.r_[rng.choice(pos, k_pos, replace=False), rng.choice(neg, cap - k_pos, replace=False)]
    return np.sort(sel)


class Calibrator:
    def __init__(self, kind):
        self.kind = kind

    def fit(self, s, y):
        if self.kind == "platt":
            from sklearn.linear_model import LogisticRegression
            z = np.log(np.clip(s, 1e-7, 1 - 1e-7) / np.clip(1 - s, 1e-7, 1))
            self.m = LogisticRegression(C=1e6, max_iter=1000).fit(z[:, None], y)
        else:
            from sklearn.isotonic import IsotonicRegression
            self.m = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(s, y)
        return self

    def __call__(self, s):
        if self.kind == "platt":
            z = np.log(np.clip(s, 1e-7, 1 - 1e-7) / np.clip(1 - s, 1e-7, 1))
            return self.m.predict_proba(z[:, None])[:, 1]
        return self.m.predict(s)


def _choose_threshold(p_val: np.ndarray, bt_cfg: dict, quick_bt=None) -> tuple[float, dict]:
    mode = bt_cfg["threshold_mode"]
    if mode == "fixed":
        return float(bt_cfg["threshold"]), {"mode": "fixed"}
    if mode == "val_top_quantile" or quick_bt is None:
        q = 1 - bt_cfg["top_quantile"]
        return float(np.quantile(p_val, q)), {"mode": "val_top_quantile", "quantile": q}
    # val_max_net: choose among validation quantiles the threshold with best validation net PnL (validation only)
    best, info = None, []
    for q in (0.9, 0.95, 0.975, 0.99, 0.995):
        thr = float(np.quantile(p_val, q))
        net, n = quick_bt(thr)
        info.append({"quantile": q, "threshold": thr, "val_net": net, "val_trades": n})
        if n >= 5 and (best is None or net > best[1]):
            best = (thr, net)
    thr = best[0] if best else float(np.quantile(p_val, 0.95))
    return thr, {"mode": "val_max_net", "candidates": info}


def label_diagnostics(data: dict, cfg: C.ExperimentConfig) -> dict:
    """Outcome mix of the bracket label and how the legacy touch label relates to it (all usable rows)."""
    out = {"kind": cfg.label.kind, "stop_mult": cfg.label.stop_mult, "decision_step_s": cfg.decision_step_s, "rows": int(len(data["y"]))}
    if cfg.label.kind != "bracket":
        out["summary"] = f"touch label, prevalence fall {data['y_fall'].mean():.4%} / rise {data['y_rise'].mean():.4%}"
        return out
    parts = []
    for side in ("fall", "rise"):
        o, g, tch = data[f"out_{side}"], data[f"gross_{side}_bps"], data[f"touch_{side}"].astype(bool)
        n = max(len(o), 1)
        d = {"tp": float((o == 0).mean()), "sl": float((o == 1).mean()), "timeout": float((o == 2).mean()),
             "touch_prevalence": float(tch.mean()),
             "touch_positives_stop_first": float((o[tch] == 1).mean()) if tch.any() else None,
             "touch_positives_tp_first": float((o[tch] == 0).mean()) if tch.any() else None,
             "mean_gross_bps_all_rows": float(np.nanmean(g)) if n else None,
             "mean_gross_bps_timeouts": float(np.nanmean(g[o == 2])) if (o == 2).any() else None}
        out[side] = d
        parts.append(f"{side}: tp {d['tp']:.3%} sl {d['sl']:.3%} timeout {d['timeout']:.3%}; touch=1 rows: "
                     f"{d['touch_positives_tp_first'] or 0:.1%} tp-first / {d['touch_positives_stop_first'] or 0:.1%} stop-first")
    both = (data["out_fall"] == 0) & (data["out_rise"] == 0)
    out["both_tp_rate"] = float(both.mean())
    out["touch_both_rate"] = float((data["touch_fall"].astype(bool) & data["touch_rise"].astype(bool)).mean())
    b = cfg.backtest
    d, k, fee = cfg.label.target_bps, cfg.label.stop_mult, 2 * b.fees.taker_bps + 2 * b.extra_slippage_bps
    if k is not None:
        if b.exit_fill in ("limit", "exact"):
            # win: d - taker - maker - entry slippage (target = resting limit); loss: k d + 2 taker + 2 slippage
            mk = b.fees.taker_bps if b.fees.maker_bps is None else b.fees.maker_bps
            win, loss = d - b.fees.taker_bps - mk - b.extra_slippage_bps, k * d + fee
            out["breakeven_precision"] = loss / (win + loss)
        else:
            out["breakeven_precision"] = (k * d + fee) / (d + k * d)   # p d - (1-p) k d - fee = 0, timeouts ignored
    parts.append(f"both sides tp {out['both_tp_rate']:.3%} (touch label: {out['touch_both_rate']:.3%})")
    if "breakeven_precision" in out:
        parts.append(f"break-even precision ~{out['breakeven_precision']:.1%} (fees+slippage {fee:.2f} bps, timeouts ignored)")
    out["summary"] = "bracket label (target before stop): " + "; ".join(parts)
    return out


def run_experiment(cfg: C.ExperimentConfig, job_id: str, log=print, progress=lambda f, m: None,
                   should_cancel=lambda: False, resume: bool = False) -> dict:
    t_start = time.time()
    C.ensure_dirs()
    eid = job_id.replace("job_", "exp_")
    rdir = C.RUNS_DIR / eid
    rdir.mkdir(parents=True, exist_ok=True)
    warnings: list[str] = []

    def check():
        if should_cancel():
            raise Cancelled("experiment cancelled")

    store.upsert_experiment({"id": eid, "job_id": job_id, "name": cfg.name, "status": "running", "created": time.time(),
                             "model": cfg.model.type + ("" if cfg.label.side == "fall" else f" [{cfg.label.side}]"), "target_bps": cfg.label.target_bps, "horizon_s": cfg.label.horizon_s,
                             "lookback_s": cfg.lookback_s, "period_start": cfg.dataset.start, "period_end": cfg.dataset.end,
                             "instrument": cfg.dataset.instrument})
    (rdir / "config.json").write_text(json.dumps(cfg.model_dump(), indent=1))
    # ------------------------------------------------ data
    progress(0.02, "dataset")
    man = D.prepare(cfg.dataset, log=log, should_cancel=should_cancel)
    check()
    data = D.load_dataset(man, cfg.label.target_bps, cfg.label.horizon_s, cfg.lookback_s, side=cfg.label.side,
                          kind=cfg.label.kind, stop_mult=cfg.label.stop_mult, decision_step_s=cfg.decision_step_s,
                          entry_book=cfg.backtest.entry_book, latency_ms=cfg.backtest.latency_entry_ms)
    if cfg.drop_features:
        unknown = sorted(set(cfg.drop_features) - set(data["X"].columns))
        if unknown:
            raise ValueError(f"drop_features: {len(unknown)} unknown feature(s) {unknown[:10]}")
        data["X"] = data["X"].drop(columns=list(cfg.drop_features))
        data["feature_names"] = list(data["X"].columns)
        log(f"[features] dropped {len(cfg.drop_features)} feature(s); {data['X'].shape[1]} remain")
    data["label_info"] = label_diagnostics(data, cfg)
    log(f"[label] {data['label_info']['summary']}")
    X, y, t = data["X"], data["y"], data["t"]
    LONG = cfg.label.side == "rise"
    SIG_SIDE = (lambda n: np.ones(n, np.int8)) if LONG else (lambda n: None)
    if len(y) < 500:
        raise ValueError(f"only {len(y)} usable rows after exclusions {data['excluded']}; choose a longer period")
    log(f"[exp] {eid}: {len(y):,} usable rows, {X.shape[1]} features, side={cfg.label.side}, "
        f"prevalence fall {data['y_fall'].mean():.4%} / rise {data['y_rise'].mean():.4%}; excluded {data['excluded']}")
    if cfg.label.side == "both":
        from .direction import run_both
        device = resolve_device(cfg.model.device) if cfg.model.type in C.TORCH_MODELS or cfg.model.type == "xgboost" else "cpu"
        params = validate_params(cfg.model.type, cfg.model.params)
        if cfg.run_baselines:
            warnings.append("side=both: baselines are not fitted; the comparison is fall-only short vs rise-only long vs combined, "
                            "plus a random-direction control at the same entry times")
        if cfg.split.mode == "walk_forward":
            warnings.append("side=both: walk-forward folds are not run; single chronological split used")
        rb = run_both(cfg, man, data, eid, log, progress, check, warnings, device, params, resume=resume)
        return _finalize(cfg, man, data, eid, job_id, rdir, t_start, log, progress, warnings, device, cfg.resolved_backtest(),
                         rb["cls"], rb["bt"], rb["control"], rb["sens"], rb["model_meta"], rb["thresholds"], rb["threshold_info"],
                         rb["seq_info"], [], rb["partitions"], rb["prev"], rb["test_range"], rolling=rb["rolling"],
                         direction=rb["direction"])
    if cfg.split.mode == "rolling":
        from .rolling import run_rolling
        device = resolve_device(cfg.model.device) if cfg.model.type in C.TORCH_MODELS or cfg.model.type == "xgboost" else "cpu"
        params = validate_params(cfg.model.type, cfg.model.params)
        rr = run_rolling(cfg, man, data, eid, log, progress, check, warnings, device, params, long=LONG)
        btc = cfg.resolved_backtest()
        cls, bt, control, sens, model_meta = rr["cls"], rr["bt"], rr["control"], rr["sens"], rr["model_meta"]
        thresholds, thr_info, seq_info, wf = rr["thresholds"], rr["threshold_info"], rr["seq_info"], []
        partitions = rr["partitions"]
        prev = {"train": float(y[t < partitions[0]["end_ms"]].mean()) if (t < partitions[0]["end_ms"]).any() else None,
                "val": float(y[(t >= partitions[1]["start_ms"]) & (t < partitions[1]["end_ms"])].mean()) if partitions[1]["rows"] else None,
                "test": float(y[(t >= partitions[2]["start_ms"]) & (t < partitions[2]["end_ms"])].mean()) if partitions[2]["rows"] else None}
        test_range = rr["holdout_range"] or (partitions[2]["start_ms"], partitions[2]["end_ms"])
        return _finalize(cfg, man, data, eid, job_id, rdir, t_start, log, progress, warnings, device, btc, cls, bt, control, sens,
                         model_meta, thresholds, thr_info, seq_info, wf, partitions, prev, test_range, rolling=rr["rolling"])
    # ------------------------------------------------ split
    s_ms, e_ms = man["period"]["start_ms"], man["period"]["end_ms"]
    parts = boundaries(s_ms, e_ms, cfg.split)
    H_ms = cfg.label.horizon_s * 1000
    part, purged = assign(t, parts, H_ms, cfg.split.embargo_s * 1000)
    idx = {p.name: np.flatnonzero(part == p.name) for p in parts}
    for p in parts:
        log(f"[split] {p.name}: {p.as_dict()['start']} .. {p.as_dict()['end']}  rows={len(idx[p.name]):,} "
            f"positives={int(y[idx[p.name]].sum()):,} purged={purged[p.name]:,}")
    for n in ("train", "val", "test"):
        if len(idx[n]) < 50 or y[idx[n]].sum() == 0:
            msg = f"{n} partition has {len(idx[n])} rows and {int(y[idx[n]].sum())} positives"
            if n == "train":
                raise ValueError(msg + "; cannot train. Use a longer period or a smaller target distance.")
            warnings.append(msg + "; metrics on it are undefined or unreliable")
    tr_idx = _subsample(idx["train"], y, cfg.model.max_train_rows, cfg.model.seed)
    if len(tr_idx) < len(idx["train"]):
        warnings.append(f"training subsampled to {len(tr_idx):,} of {len(idx['train']):,} rows (max_train_rows)")
    # ------------------------------------------------ models
    device = resolve_device(cfg.model.device) if cfg.model.type in C.TORCH_MODELS or cfg.model.type == "xgboost" else "cpu"
    params = validate_params(cfg.model.type, cfg.model.params)
    seq_info = {}
    specs = [("model", cfg.model.type, params)]
    if cfg.run_baselines:
        specs += [("baseline_dummy", "dummy", {}), ("baseline_logreg", "logreg", validate_params("logreg", {}))]
    grid = None
    if cfg.model.type in C.SEQUENCE_MODELS:
        grid = D.load_sequence_grid(man)
    preds: dict[str, np.ndarray] = {}
    model_meta: dict[str, dict] = {}
    for si, (role, mtype, prm) in enumerate(specs):
        check()
        progress(0.1 + 0.5 * si / len(specs), f"fit {role}")
        a = make_adapter(mtype, prm, cfg.model.seed, device if role == "model" else "cpu")
        a.feature_names = list(X.columns)
        kw = {}
        if role == "model" and mtype in C.TORCH_MODELS:
            a.ckpt_dir = rdir
            a.resume = resume
            if a.uses_sequences:
                from .nets import SEQ_CHANNELS
                seq_len = a.bind_sequences(grid["t"].to_numpy(), grid.select(SEQ_CHANNELS).to_numpy(), grid["mask"].to_numpy(),
                                           cfg.lookback_s, man["seq_resolution_s"], parts[0].end)
                seq_info = {"seq_len": seq_len, "resolution_s": man["seq_resolution_s"] * prm["seq_stride"],
                            "base_resolution_s": man["seq_resolution_s"], "channels": len(SEQ_CHANNELS) + 1,
                            "approx_batch_mb": round(prm["batch_size"] * seq_len * (len(SEQ_CHANNELS) + 1) * 4 / 2**20, 1)}
                log(f"[seq] look-back {cfg.lookback_s}s -> {seq_len} steps at {seq_info['resolution_s']}s effective resolution")
                kw = {"t": t[tr_idx], "tv": t[idx["val"]]}
        for w in resource_warnings(mtype, prm, len(tr_idx), seq_info.get("seq_len"), device):
            warnings.append(w)
            log(f"[exp] WARNING: {w}")
        t0 = time.time()
        try:
            a.fit(X.values[tr_idx], y[tr_idx], X.values[idx["val"]], y[idx["val"]], log=log, should_cancel=should_cancel, **kw)
        except KeyboardInterrupt:
            raise Cancelled("cancelled during training")
        fit_s = time.time() - t0
        scores = a.predict_score(X.values, t) if (mtype in C.SEQUENCE_MODELS) else a.predict_score(X.values)
        calibrated = a.calibrated
        cal_kind = cfg.model.calibration if role == "model" else "none"
        if role == "model" and mtype == "svc" and cal_kind == "none":
            cal_kind = "platt"
            log("[exp] SVC outputs scores; applying Platt calibration fitted on the validation set")
        if cal_kind != "none" and len(idx["val"]) and 0 < y[idx["val"]].sum() < len(idx["val"]):
            cal = Calibrator(cal_kind).fit(scores[idx["val"]], y[idx["val"]])
            preds[f"{role}_raw"] = scores
            scores = cal(scores)
            calibrated = True
            warnings.append(f"{role}: {cal_kind} calibration fitted on VALIDATION; validation metrics of calibrated scores are in-sample for the calibrator")
        preds[role] = scores
        a.save(rdir / role)
        imp = a.feature_importance()
        model_meta[role] = {"type": mtype, "params": prm, "fit_seconds": round(fit_s, 2), "calibrated_probability": bool(calibrated),
                            "calibration": cal_kind, "history": a.history, "diagnostics": a.diagnostics(),
                            "importance": dict(sorted(imp.items(), key=lambda kv: -kv[1])[:40]) if imp else None,
                            "resumable": a.resumable, "device": device if role == "model" else "cpu"}
        log(f"[exp] {role} ({mtype}) fitted in {fit_s:.1f}s")
    # ------------------------------------------------ classification metrics
    check()
    progress(0.65, "metrics")
    ts = pd.to_datetime(t, unit="ms", utc=True)
    rv_col = next((c for c in (f"rv_bps_w{w}" for w in (300, 600, 120, 60, 900, 1200, 30)) if c in X.columns), None)
    if rv_col:
        rv = X[rv_col].to_numpy()
        q1, q2 = np.nanquantile(rv[idx["train"]], [1 / 3, 2 / 3])   # regime cut-offs from TRAINING data
        regime = np.where(rv <= q1, "low_vol", np.where(rv <= q2, "mid_vol", "high_vol"))
    else:
        regime = np.full(len(t), "n/a")
    session = np.where(X["us_session"].to_numpy() > 0, "US cash session", "outside US session") if "us_session" in X.columns else np.full(len(t), "n/a")
    cls: dict = {}
    thresholds = {}
    for role in preds:
        if role.endswith("_raw"):
            continue
        p = preds[role]
        is_prob = model_meta[role]["calibrated_probability"]
        thr, _ = _choose_threshold(p[idx["val"]], {**cfg.backtest.model_dump(), "threshold_mode": "val_top_quantile"
                                                   if cfg.backtest.threshold_mode == "val_max_net" else cfg.backtest.threshold_mode})
        thresholds[role] = thr
        cls[role] = {}
        for n in ("train", "val", "test"):
            ii = idx[n]
            cls[role][n] = MT.classification(y[ii], p[ii], thr, is_prob)
            cls[role][n]["curves"] = MT.curves(y[ii], p[ii])
            cls[role][n]["calibration"] = MT.calibration_table(y[ii], p[ii])
            cls[role][n]["thresholds"] = MT.threshold_table(y[ii], p[ii], np.unique(np.quantile(p[idx["val"]], [0.5, 0.8, 0.9, 0.95, 0.975, 0.99, 0.995])))
            cls[role][n]["by_day"] = MT.by_group(y[ii], p[ii], ts[ii].strftime("%Y-%m-%d").to_numpy(), thr, is_prob)
            cls[role][n]["by_week"] = MT.by_group(y[ii], p[ii], ts[ii].strftime("%G-W%V").to_numpy(), thr, is_prob)
            cls[role][n]["by_regime"] = MT.by_group(y[ii], p[ii], regime[ii], thr, is_prob)
            cls[role][n]["by_session"] = MT.by_group(y[ii], p[ii], session[ii], thr, is_prob)
        log(f"[metrics] {role}: " + "  ".join(
            f"{n} AUC={_f(cls[role][n].get('roc_auc'))} PR-AUC={_f(cls[role][n].get('pr_auc'))} prec={_f(cls[role][n].get('precision'))}"
            for n in ("train", "val", "test")))
    # walk-forward (classification only, inside train+val; test untouched)
    wf = []
    if cfg.split.mode == "walk_forward" and cfg.model.type not in C.SEQUENCE_MODELS:
        for f in walk_forward(t, parts, cfg.split, H_ms, cfg.split.embargo_s * 1000):
            check()
            if len(f["train_idx"]) < 200 or len(f["val_idx"]) < 50 or y[f["train_idx"]].sum() == 0:
                wf.append({"fold": f["fold"], "skipped": "too few rows/positives"})
                continue
            a = make_adapter(cfg.model.type, params, cfg.model.seed, device)
            a.feature_names = list(X.columns)
            a.fit(X.values[f["train_idx"]], y[f["train_idx"]], X.values[f["val_idx"]], y[f["val_idx"]], log=lambda *_: None,
                  should_cancel=should_cancel)
            pv = a.predict_score(X.values[f["val_idx"]])
            c = MT.classification(y[f["val_idx"]], pv, float(np.quantile(pv, 0.95)), a.calibrated)
            wf.append({"fold": f["fold"], "interval": [pd.Timestamp(v, unit="ms", tz="UTC").isoformat() for v in f["interval"]],
                       "train_rows": int(len(f["train_idx"])), "val_rows": int(len(f["val_idx"])),
                       "val_prevalence": c.get("prevalence"), "val_auc": c.get("roc_auc"), "val_pr_auc": c.get("pr_auc")})
            log(f"[walk-forward] fold {f['fold']}: val AUC={_f(c.get('roc_auc'))} PR-AUC={_f(c.get('pr_auc'))}")
    elif cfg.split.mode == "walk_forward":
        warnings.append("walk-forward refits are not run for sequence models (runtime); single chronological split used")
    # ------------------------------------------------ backtests
    check()
    progress(0.75, "backtest")
    btc = cfg.resolved_backtest()
    stale_ms = cfg.dataset.quality.stale_s * 1000

    @lru_cache(maxsize=8)
    def book_loader(t0, t1):
        return D.load_book_window(man, t0, t1)

    def run_bt(role, n, variants):
        ii = idx[n]
        p0 = next(pp for pp in parts if pp.name == n)
        return BT.run_partition(book_loader, t[ii], preds[role][ii], data["bid"][ii], variants, p0.start, p0.end, stale_ms, should_cancel,
                                sig_side=SIG_SIDE(len(ii)), sig_ask=data["ask"][ii])

    def quick_bt(thr):
        r = run_bt("model", "val", {"q": (thr, btc)})["q"]
        return (float(r["trades"]["net"].sum()) if len(r["trades"]) else 0.0), len(r["trades"])

    thr_model, thr_info = _choose_threshold(preds["model"][idx["val"]], btc, quick_bt)
    thresholds["model"] = thr_model
    log(f"[backtest] entry threshold {thr_model:.5f} chosen on validation ({thr_info['mode']})")
    bt: dict = {}
    trades_out = {}
    for role in [r for r in preds if not r.endswith("_raw")]:
        bt[role] = {}
        for n in ("val", "test"):
            if role == "baseline_dummy":
                continue
            r = run_bt(role, n, {"base": (thresholds[role], btc)})["base"]
            p0 = next(pp for pp in parts if pp.name == n)
            bt[role][n] = {"summary": BT.summarize(r["trades"], p0.start, p0.end), "skipped": r["skipped"], "candidates": r["candidates"],
                           "equity": BT.equity_curve(r["trades"])}
            trades_out[(role, n)] = r["trades"]
            s = bt[role][n]["summary"]
            log(f"[backtest] {role} {n}: trades={s['trades']} gross={s.get('gross', 0):.2f} fees={s.get('fees', 0):.2f} "
                f"net={s.get('net', 0):.2f} USD win={_f(s.get('win_rate'))} avg={_f(s.get('avg_ret_bps'))} bps")
    # random-entry control: same number of signals at random validation/test times (same policy)
    rng = np.random.default_rng(cfg.model.seed)
    control = {}
    for n in ("val", "test"):
        ii = idx[n]
        k = int((preds["model"][ii] >= thr_model).sum())
        if k:
            rs = np.zeros(len(ii))
            rs[rng.choice(len(ii), k, replace=False)] = 1.0
            p0 = next(pp for pp in parts if pp.name == n)
            r = BT.run_partition(book_loader, t[ii], rs, data["bid"][ii], {"r": (0.5, btc)}, p0.start, p0.end, stale_ms, should_cancel,
                                 sig_side=SIG_SIDE(len(ii)), sig_ask=data["ask"][ii])["r"]
            control[n] = BT.summarize(r["trades"], p0.start, p0.end)
    # sensitivity (model, val and test)
    sens = {}
    if cfg.sensitivity:
        check()
        progress(0.85, "sensitivity")
        variants = {}
        for fee in (0.0, 0.45, 0.9, 1.8, 4.5):
            variants[f"fee_bps={fee}"] = (thr_model, {**btc, "fees": {**btc["fees"], "taker_bps": fee}})
        for sl in (0.0, 0.5, 1.0, 2.0):
            variants[f"extra_slip_bps={sl}"] = (thr_model, {**btc, "extra_slippage_bps": sl})
        for lat in (0, 250, 1000, 2000, 5000):
            variants[f"latency_ms={lat}"] = (thr_model, {**btc, "latency_entry_ms": lat, "latency_exit_ms": lat})
        for xf in ("market", "limit"):
            if btc.get("exit_fill", "market") != xf:
                variants[f"exit_fill={xf}"] = (thr_model, {**btc, "exit_fill": xf})
        for n in ("val", "test"):
            rr = run_bt("model", n, variants)
            p0 = next(pp for pp in parts if pp.name == n)
            sens[n] = []
            for kname, r in rr.items():
                s = BT.summarize(r["trades"], p0.start, p0.end)
                sens[n].append({"variant": kname, "trades": s["trades"], "net": s.get("net", 0.0), "gross": s.get("gross", 0.0),
                                "avg_ret_bps": s.get("avg_ret_bps"), "win_rate": s.get("win_rate")})
    # ------------------------------------------------ artifacts
    check()
    progress(0.92, "artifacts")
    pdf = pd.DataFrame({"t": t, "partition": part, "y": y, "bid": data["bid"], "ask": data["ask"],
                        "fwd_drop_bps": data["fwd_drop_bps"], "fwd_rise_bps": data["fwd_rise_bps"], "regime": regime})
    for role, p in preds.items():
        pdf[f"score_{role}"] = p
    pdf.to_parquet(rdir / "predictions.parquet", index=False)
    for (role, n), df in trades_out.items():
        if len(df):
            df.to_parquet(rdir / f"trades_{role}_{n}.parquet", index=False)
    partitions = [p.as_dict() | {"rows": int(len(idx[p.name])), "positives": int(y[idx[p.name]].sum()), "purged": purged[p.name]}
                  for p in parts]
    prev = {n: float(y[idx[n]].mean()) if len(idx[n]) else None for n in idx}
    return _finalize(cfg, man, data, eid, job_id, rdir, t_start, log, progress, warnings, device, btc, cls, bt, control, sens,
                     model_meta, thresholds, thr_info, seq_info, wf, partitions, prev, (parts[2].start, parts[2].end))


def _finalize(cfg, man, data, eid, job_id, rdir, t_start, log, progress, warnings, device, btc, cls, bt, control, sens,
              model_meta, thresholds, thr_info, seq_info, wf, partitions, prev, test_range, rolling=None, direction=None) -> dict:
    X, y = data["X"], data["y"]
    n_test = store.record_test_access(man["dataset_id"], int(test_range[0]), int(test_range[1]), eid)
    if n_test > 1:
        warnings.append(f"This test window has now been evaluated {n_test} times (all experiments on this dataset period). "
                        "Selecting among these experiments by test results makes the test set a validation set.")
    rt_cost = 2 * btc["fees"]["taker_bps"] + 2 * btc["extra_slippage_bps"]
    med_spread = float(np.nanmedian(X["spread_bps"])) if "spread_bps" in X.columns else None
    if cfg.label.target_bps < 10 * (rt_cost + (med_spread or 0)):
        warnings.append(f"Target {cfg.label.target_bps} bps vs round-trip fees+extra slippage {rt_cost:.2f} bps and median spread "
                        f"{_f(med_spread)} bps: costs consume {100 * (rt_cost + (med_spread or 0)) / cfg.label.target_bps:.0f}% of the target move")
    warnings += man.get("warnings", [])
    result = {
        "experiment_id": eid, "job_id": job_id, "created_utc": pd.Timestamp.now(tz="UTC").isoformat(), "config": cfg.model_dump(),
        "resolved_backtest": btc, "dataset": {k: man[k] for k in ("dataset_id", "fingerprint", "versions", "period", "days", "missing_days",
                                                                  "quality_totals", "per_day", "warnings", "keys", "rows_total")},
        "rows": {"usable": int(len(y)), "excluded": data["excluded"], "rows_in_period": data["rows_in_period"]},
        "features": list(X.columns), "feature_groups": {g: C.FEATURE_GROUPS[g] for g in cfg.dataset.feature_groups},
        "partitions": partitions, "split_mode": cfg.split.mode, "rolling": rolling, "label_side": cfg.label.side, "direction": direction,
        "embargo_s": cfg.split.embargo_s, "label": {"target_bps": cfg.label.target_bps, "horizon_s": cfg.label.horizon_s, "prevalence": prev,
                                     "kind": cfg.label.kind, "stop_mult": cfg.label.stop_mult, "outcomes": data.get("label_info")},
        "models": model_meta, "classification": cls, "walk_forward": wf, "thresholds": thresholds, "threshold_selection": thr_info,
        "backtest": bt, "random_entry_control": control, "sensitivity": sens, "sequence": seq_info,
        "warnings": warnings, "test_evaluations": n_test, "code": code_version(), "environment": environment(device),
        "seed": cfg.model.seed, "duration_s": round(time.time() - t_start, 1),
        "reproducibility": ("Seeds fixed for numpy, model libraries and torch (rolling mode: seed + window index). GPU (cuDNN) kernels "
                            "and multithreaded tree building can still give small run-to-run differences; LightGBM uses deterministic=True."),
        "median_spread_bps": med_spread}
    (rdir / "result.json").write_text(json.dumps(result, default=_json_default))
    (rdir / "metrics.json").write_text(json.dumps({"classification": {r: {n: {k: v for k, v in m.items() if k not in ("curves", "calibration", "by_day", "by_week", "by_regime", "by_session", "thresholds")}
                                                                          for n, m in d.items()} for r, d in cls.items()},
                                                   "backtest": {r: {n: v["summary"] for n, v in d.items()} for r, d in bt.items()},
                                                   "thresholds": thresholds, "test_evaluations": n_test,
                                                   "direction": (direction or {}).get("diagnostics"),
                                                   "rolling": {k: v for k, v in (rolling or {}).items() if k != "windows"} or None},
                                                  default=_json_default, indent=1))
    progress(0.96, "report")
    from .report import build_report
    rp = build_report(eid)
    log(f"[report] {rp}")
    mv, mt = cls["model"].get("val", {}), cls["model"].get("test", {})
    bv, btt = bt["model"].get("val", {}).get("summary", {}), bt["model"].get("test", {}).get("summary", {})
    store.upsert_experiment({"id": eid, "job_id": job_id, "name": cfg.name, "status": "completed", "created": t_start,
                             "finished": time.time(), "model": cfg.model.type + ("" if cfg.label.side == "fall" else f" [{cfg.label.side}]"),
                             "dataset_id": man["dataset_id"], "instrument": cfg.dataset.instrument,
                             "period_start": cfg.dataset.start, "period_end": cfg.dataset.end, "target_bps": cfg.label.target_bps,
                             "horizon_s": cfg.label.horizon_s, "lookback_s": cfg.lookback_s, "val_auc": mv.get("roc_auc"),
                             "val_pr_auc": mv.get("pr_auc"), "val_logloss": mv.get("log_loss"), "val_net": bv.get("net"),
                             "test_auc": mt.get("roc_auc"), "test_pr_auc": mt.get("pr_auc"), "test_net": btt.get("net"),
                             "test_max_dd": btt.get("max_drawdown"), "test_trades": btt.get("trades"), "test_evaluations": n_test,
                             "prevalence": float(data["y"].mean()), "duration_s": result["duration_s"],
                             "summary": json.dumps({"val_trades": bv.get("trades"), "warnings": len(warnings), "split_mode": cfg.split.mode,
                                                   "side": cfg.label.side,
                                                   "direction_auc_val": ((direction or {}).get("diagnostics", {}).get("val") or {}).get("direction_auc"),
                                                   "direction_auc_test": ((direction or {}).get("diagnostics", {}).get("test") or {}).get("direction_auc")})})
    log(f"[exp] {eid} completed in {result['duration_s']}s")
    return result


def _f(v, d=4):
    return "n/a" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{d}f}"


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, pd.Timestamp):
        return o.isoformat()
    return str(o)


def estimate(cfg: C.ExperimentConfig) -> dict:
    """Rough resource preview (no data loading beyond the manifest if present)."""
    st = D.cache_status(cfg.dataset)
    days = st["days_with_data"]
    rows = days * 86400 / (cfg.dataset.sample_step_s if cfg.dataset.sampling == "grid" else 2)
    n_feat = None
    try:
        man = D.load_manifest(cfg.dataset.dataset_id())
        rows = man["rows_total"]
        n_feat = sum(1 for c, w in man["feature_windows"].items() if w <= cfg.lookback_s and c not in set(cfg.drop_features))
    except Exception:
        pass
    tr = rows * cfg.split.train_frac
    if cfg.model.max_train_rows:
        tr = min(tr, cfg.model.max_train_rows)
    params = validate_params(cfg.model.type, cfg.model.params)
    seq_len = None
    if cfg.model.type in C.SEQUENCE_MODELS:
        seq_len = max(int(cfg.lookback_s // (cfg.dataset.seq_resolution_s * params["seq_stride"])), 2)
    dev = resolve_device(cfg.model.device) if cfg.model.type in C.TORCH_MODELS or cfg.model.type == "xgboost" else "cpu"
    mem_gb = rows * (n_feat or 120) * 8 / 2**30 * 2.5
    roll = None
    if cfg.split.mode == "rolling":
        from .splits import rolling_layout
        import pandas as _pd
        s_ms = int(_pd.Timestamp(cfg.dataset.start, tz="UTC").value // 10**6) if _pd.Timestamp(cfg.dataset.start).tzinfo is None else int(_pd.Timestamp(cfg.dataset.start).value // 10**6)
        e_ms = int(_pd.Timestamp(cfg.dataset.end, tz="UTC").value // 10**6) if _pd.Timestamp(cfg.dataset.end).tzinfo is None else int(_pd.Timestamp(cfg.dataset.end).value // 10**6)
        try:
            wins, h0 = rolling_layout(s_ms, e_ms, cfg.split, cfg.label.horizon_s * 1000, cfg.split.embargo_s * 1000)
            per_win = rows * cfg.split.roll_train_s / max(days * 86400, 1)
            roll = {"windows": len(wins), "holdout_windows": sum(w["segment"] == "holdout" for w in wins),
                    "train_rows_per_window": int(per_win), "fits": len(wins) * (3 if cfg.run_baselines else 1)}
        except ValueError as e:
            roll = {"error": str(e)}
    return {"days": days, "days_cached": st["days_cached"], "est_rows": int(rows), "est_train_rows": int(tr), "features": n_feat,
            "seq_len": seq_len, "est_dataset_ram_gb": round(mem_gb, 2), "device": dev,
            "est_prep_minutes_uncached": round((days - st["days_cached"]) * 3 / 60 * (5 / max(cfg.dataset.sample_step_s, 1)) ** 0.3, 1),
            "rolling": roll,
            "warnings": resource_warnings(cfg.model.type, params, int(tr), seq_len, dev) +
                        ([f"rolling: {roll['windows']} windows x {3 if cfg.run_baselines else 1} fits"] if roll and roll.get("windows", 0) > 60 else [])}
