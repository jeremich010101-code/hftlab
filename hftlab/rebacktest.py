"""Re-run the backtest of a finished experiment with different trading-policy settings, WITHOUT retraining.

Every experiment saves `predictions.parquet`: the out-of-sample score of every validation/test row (rolling mode:
the score from the window that was trained for that block, plus that window's threshold). The backtest only needs
those scores, the timestamps, the bid/ask and the order book, so the saved predictions are reused directly. The model
files in `model/` are NOT used: in rolling mode they hold only the LAST window's model, which cannot reproduce the
per-window predictions.

Usage (Python):
    from hftlab.rebacktest import rebacktest, rebacktest_many
    r = rebacktest("exp_20261104_182700_e27a37", {"stop_mult": 2.0, "fees": {"taker_bps": 0.45}})
    grid = rebacktest_many("exp_...", {"lat0": {"latency_entry_ms": 0, "latency_exit_ms": 0},
                                       "tp10": {"target_bps": 10}})
Usage (CLI):
    python -m hftlab.rebacktest exp_... --set stop_mult=2 --set fees.taker_bps=0.45 [--partitions val] [--roles all]
    python -m hftlab.rebacktest exp_... --variants grid.json      # {"name": {overrides}, ...}

What can be changed: any `BacktestConfig` field (target / stop / time exit / latency / size / fees / slippage /
funding / cooldown / max positions / trigger / reference / threshold / exit_fill = market | limit | exact, with
fees.maker_bps for limit take-profits).
Threshold rules (validation-only selection is kept):
  * single split: threshold_mode / threshold / top_quantile are re-applied to the saved VALIDATION scores
    (val_max_net re-runs the validation backtest for each candidate quantile).
  * rolling: per-window thresholds were fitted on each window's inner-validation scores, which are not saved.
    Supported: threshold_mode = fixed (any value), or the original threshold settings (saved per-window thresholds).
  * side = both: entries come from the saved combined signals (combine.* settings); backtest threshold fields are
    unused there.
Test-set discipline: each re-backtest that includes the test partition is logged in `test_access` like an experiment.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from . import backtest as BT
from . import config as C
from . import dataset as D
from . import store
from .experiment import _choose_threshold, _f, _json_default

DAY = 86_400_000
THR_KEYS = ("threshold_mode", "threshold", "top_quantile")
BOTH_STRATEGIES = ("combined", "fall_only_short", "rise_only_long")


def _deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


class _Run:
    """Everything loaded once from a finished experiment."""

    def __init__(self, exp_id: str):
        if not exp_id.replace("_", "").isalnum():
            raise ValueError("invalid experiment id")
        self.eid = exp_id
        self.rdir = C.RUNS_DIR / exp_id
        rp = self.rdir / "result.json"
        if not rp.exists():
            raise FileNotFoundError(f"{rp} not found (experiment not completed?)")
        self.result = json.loads(rp.read_text())
        self.cfg = C.stored_experiment_config(self.result["config"])
        self.mode = self.cfg.split.mode
        self.side = self.cfg.label.side
        self.man = D.load_manifest(self.result["dataset"]["dataset_id"])
        self.stale_ms = self.cfg.dataset.quality.stale_s * 1000
        self.parts = {p["name"]: p for p in self.result["partitions"]}
        self.pred = pd.read_parquet(self.rdir / "predictions.parquet")
        self.book_loader = lru_cache(maxsize=8)(lambda t0, t1: D.load_book_window(self.man, t0, t1))
        self.rolling = self.mode == "rolling"
        # per-row partition name ("val" / "test") and block id; block end = trades may not cross it
        if "partition" in self.pred.columns:            # single chronological split (fixed / walk_forward)
            self.pname = self.pred["partition"].astype(str).to_numpy()
            self.block = self.pname
            self.block_end = {n: int(self.parts[n]["end_ms"]) for n in ("val", "test")}
        else:                                            # rolling / side=both (segment dev|holdout)
            seg = self.pred["segment"].astype(str).to_numpy()
            self.pname = np.where(seg == "dev", "val", np.where(seg == "holdout", "test", ""))
            self.block = self.pred["window"].to_numpy()
            wins = (self.result.get("rolling") or {}).get("windows") or []
            if self.rolling:
                self.block_end = {int(w["window"]): int(w["test_end"]) for w in wins}
            else:                                        # side=both on a single split: one block, ends at partition end
                self.block = self.pname
                self.block_end = {n: int(self.parts[n]["end_ms"]) for n in ("val", "test")}
        self.bounds = {n: (int(self.parts[n]["start_ms"]), int(self.parts[n]["end_ms"])) for n in ("val", "test")}
        if self.side == "both" and self.rolling:         # direction.py measures the dev period from its first row
            dv = self.pname == "val"
            if dv.any():
                self.bounds["val"] = (int(self.pred["t"].to_numpy()[dv].min()), self.bounds["val"][1])

    # --------------------------------------------------------------- signal streams
    def roles(self, roles) -> list[str]:
        if self.side == "both":
            avail = list(BOTH_STRATEGIES)
            default = ["combined"]
        else:
            avail = [c[len("score_"):] for c in self.pred.columns
                     if c.startswith("score_") and not c.endswith("_raw") and c != "score_baseline_dummy"]
            default = ["model"]
        if roles is None:
            return default
        if roles == "all" or roles == ["all"]:
            return avail
        bad = [r for r in roles if r not in avail]
        if bad:
            raise ValueError(f"unknown roles {bad}; available: {avail}")
        return list(roles)

    def signals(self, role: str) -> tuple[np.ndarray, np.ndarray]:
        """(score, side) per row. side: -1 short, +1 long, 0 = never trade."""
        p = self.pred
        n = len(p)
        if self.side == "both":
            if role == "combined":
                sd = p["combined_side"].to_numpy().astype(np.int8)
            elif role == "fall_only_short":
                sd = np.where(p["score_fall"].to_numpy() >= p["thr_fall"].to_numpy(), -1, 0).astype(np.int8)
            else:
                sd = np.where(p["score_rise"].to_numpy() >= p["thr_rise"].to_numpy(), 1, 0).astype(np.int8)
            return (sd != 0).astype(float), sd
        sd = np.full(n, 1 if self.side == "rise" else -1, np.int8)
        return p[f"score_{role}"].to_numpy(), sd

    def thresholds(self, role: str, score: np.ndarray, btc: dict) -> dict:
        """Entry threshold per block (validation-only selection)."""
        if self.side == "both":
            return {b: 0.5 for b in self.block_end}
        if self.rolling:
            orig = self.cfg.backtest.model_dump()
            if btc["threshold_mode"] == "fixed":
                return {b: float(btc["threshold"]) for b in self.block_end}
            if all(btc[k] == orig[k] for k in THR_KEYS) and f"threshold_{role}" in self.pred.columns:
                th = self.pred[f"threshold_{role}"].to_numpy()
                out = {}
                for b in np.unique(self.block):
                    out[int(b)] = float(th[self.block == b][0])
                return out
            raise ValueError("rolling experiment: per-window thresholds were fitted on inner-validation scores that are "
                             "not saved. Use threshold_mode='fixed' or keep the original threshold settings "
                             f"({ {k: orig[k] for k in THR_KEYS} }).")
        pv = score[self.pname == "val"]
        if len(pv) == 0:
            raise ValueError("no validation rows saved; cannot choose a threshold")
        mode = btc["threshold_mode"]
        if role != "model" and mode == "val_max_net":    # same as the experiment: baselines use the top quantile
            mode = "val_top_quantile"
        quick = None
        if mode == "val_max_net":
            def quick(thr):
                r = self.backtest(score, *self.signals(role)[1:], {b: thr for b in self.block_end}, "val", {"q": btc})["q"]
                return (float(r["trades"]["net"].sum()) if len(r["trades"]) else 0.0), len(r["trades"])
        thr, info = _choose_threshold(pv, {**btc, "threshold_mode": mode}, quick)
        self.last_thr_info = info
        return {b: thr for b in self.block_end}

    # --------------------------------------------------------------- core loop
    def backtest(self, score, side, thr_by_block: dict, part: str, variants: dict[str, dict], should_cancel=lambda: False) -> dict:
        """Backtest all `variants` (name -> resolved backtest dict) over one partition, block by block, one UTC
        day of book at a time. Position limit / cooldown state carries across blocks (as in the experiment)."""
        t_all = self.pred["t"].to_numpy().astype(np.int64)
        bid_all, ask_all = self.pred["bid"].to_numpy(), self.pred["ask"].to_numpy()
        states = {k: BT.new_state() for k in variants}
        max_span = max(int(c["time_exit_s"] * 1000 + c["latency_entry_ms"] + c["latency_exit_ms"]) for c in variants.values()) + 120_000
        m_part = (self.pname == part) & (side != 0)
        if not m_part.any():
            return {k: BT.finish(v) for k, v in states.items()}
        blocks = pd.unique(self.block[m_part])
        blocks = sorted(blocks, key=lambda b: t_all[m_part & (self.block == b)].min())
        span = max_span - 120_000
        p_start, p_end = self.bounds[part]
        s_ms, e_ms = int(self.man["period"]["start_ms"]), int(self.man["period"]["end_ms"])
        for b in blocks:
            m = m_part & (self.block == b)
            key = int(b) if self.rolling else b
            thr, end = thr_by_block[key], self.block_end[key]
            if not (score[m] >= thr).any():
                continue
            tt = t_all[m]
            if self.rolling and self.side != "both":
                # rolling.py: one book per test block
                w_lo = next(int(w["test_start"]) for w in self.result["rolling"]["windows"] if int(w["window"]) == key)
                chunks = [(np.ones(len(tt), bool), (w_lo - 600_000, min(end, e_ms) + max_span))]
            else:
                chunks = []
                for d0 in np.unique(tt // DAY):
                    lo, hi = int(d0 * DAY), int(d0 * DAY + DAY)
                    if self.side == "both":      # direction.py
                        win = (max(lo - 600_000, s_ms - 600_000), min(hi + max_span, e_ms + 120_000))
                    else:                        # experiment.py / backtest.run_partition
                        win = (max(lo - 600_000, p_start - 600_000), min(hi + span + 120_000, p_end + 120_000))
                    chunks.append(((tt // DAY) == d0, win))
            for mm, win in chunks:
                if should_cancel():
                    raise KeyboardInterrupt("cancelled")
                if not (score[m][mm] >= thr).any():
                    continue
                book = self.book_loader(*win)
                for k, c in variants.items():
                    BT.run(book, tt[mm], score[m][mm], bid_all[m][mm], thr, c, end, self.stale_ms, states[k],
                           sig_side=side[m][mm], sig_ask=ask_all[m][mm])
        return {k: BT.finish(v) for k, v in states.items()}


def resolve_overrides(cfg: C.ExperimentConfig, overrides: dict) -> dict:
    """Merge overrides into the experiment's BacktestConfig, validate, resolve label defaults."""
    merged = _deep_merge(cfg.backtest.model_dump(), overrides or {})
    new = cfg.model_copy(update={"backtest": C.BacktestConfig(**merged)})
    return new.resolved_backtest()


def rebacktest_many(exp_id: str, variants: dict[str, dict], roles=None, partitions=("val", "test"), save: bool = True,
                    log=print, should_cancel=lambda: False) -> dict:
    """Backtest several override sets against one finished experiment's saved predictions (no retraining).

    variants: {name: overrides}; overrides are partial BacktestConfig dicts (nested `fees` allowed).
    roles: None = main model (side=both: combined); "all" or a list (e.g. ["model", "baseline_logreg"];
           side=both: "combined", "fall_only_short", "rise_only_long").
    Returns {"variants": {name: {"backtest": resolved, "threshold": ..., role: {part: summary...}}}, "table": DataFrame, ...}.
    """
    t0 = time.time()
    run = _Run(exp_id)
    partitions = [p for p in partitions if p in ("val", "test")]
    if not variants:
        variants = {"original": {}}
    resolved = {name: resolve_overrides(run.cfg, ov) for name, ov in variants.items()}
    roles = run.roles(roles)
    warnings = []
    if run.side == "both" and any(any(k in ov for k in THR_KEYS) for ov in variants.values()):
        warnings.append("side=both: backtest threshold settings are ignored; entries are the saved combined signals")
    rb_id = "rb_" + time.strftime("%Y%m%d_%H%M%S") + "_" + hashlib.sha1(
        json.dumps([variants, roles, partitions], sort_keys=True, default=str).encode()).hexdigest()[:6]
    log(f"[rebacktest] {exp_id} ({run.mode}, side={run.side}): {len(resolved)} variant(s) x roles {roles} x {partitions}")

    out = {name: {"overrides": variants[name], "backtest": resolved[name], "thresholds": {}, "results": {}} for name in resolved}
    trades = {}
    for role in roles:
        score, side = run.signals(role)
        # variants that share threshold settings share one threshold and one pass over the book
        groups: dict[str, list[str]] = {}
        thr_cache = {}
        for name, btc in resolved.items():
            gkey = json.dumps({k: btc[k] for k in THR_KEYS}) if run.side != "both" else "both"
            if btc["threshold_mode"] == "val_max_net" and not run.rolling and run.side != "both":
                gkey = name                                   # val_max_net depends on the whole policy
            groups.setdefault(gkey, []).append(name)
        for gkey, names in groups.items():
            thr = run.thresholds(role, score, resolved[names[0]])
            thr_cache[gkey] = thr
            vals = list(thr.values())
            thr_show = float(vals[0]) if len(set(vals)) == 1 else float(np.median(vals))
            for name in names:
                out[name]["thresholds"][role] = {"value": thr_show, "per_block": len(set(vals)) > 1,
                                                 "info": getattr(run, "last_thr_info", None) if not run.rolling else None}
            for part in partitions:
                rr = run.backtest(score, side, thr, part, {n: resolved[n] for n in names}, should_cancel)
                for name, r in rr.items():
                    s = BT.summarize(r["trades"], *run.bounds[part])
                    out[name]["results"].setdefault(role, {})[part] = {"summary": s, "skipped": r["skipped"],
                                                                      "candidates": r["candidates"], "equity": BT.equity_curve(r["trades"])}
                    trades[(name, role, part)] = r["trades"]
                    log(f"[rebacktest] {name} | {role} {part}: trades={s['trades']} gross={s.get('gross', 0):.2f} "
                        f"fees={s.get('fees', 0):.2f} net={s.get('net', 0):.2f} avg={_f(s.get('avg_ret_bps'))} bps "
                        f"win={_f(s.get('win_rate'))}")
    n_test = None
    if "test" in partitions:
        n_test = store.record_test_access(run.man["dataset_id"], int(run.parts["test"]["start_ms"]), int(run.parts["test"]["end_ms"]),
                                          f"{exp_id}/{rb_id}")
        warnings.append(f"test window now evaluated {n_test} times; choosing a policy by its test result turns the test "
                        "set into a validation set: choose on 'val', report 'test' once")
    rows = []
    for name, v in out.items():
        for role, d in v["results"].items():
            for part, r in d.items():
                s = r["summary"]
                rows.append({"variant": name, "role": role, "partition": part, "threshold": v["thresholds"][role]["value"],
                             "trades": s["trades"], "gross": s.get("gross", 0.0), "fees": s.get("fees", 0.0),
                             "funding": s.get("funding", 0.0), "net": s.get("net", 0.0), "avg_ret_bps": s.get("avg_ret_bps"),
                             "win_rate": s.get("win_rate"), "max_drawdown": s.get("max_drawdown"),
                             "profit_factor": s.get("profit_factor"), "daily_sharpe_ann": s.get("daily_sharpe_ann")})
    table = pd.DataFrame(rows)
    res = {"rebacktest_id": rb_id, "experiment_id": exp_id, "created_utc": pd.Timestamp.now(tz="UTC").isoformat(),
           "split_mode": run.mode, "label_side": run.side, "roles": roles, "partitions": partitions, "variants": out,
           "original": {"backtest": run.result.get("resolved_backtest"), "thresholds": run.result.get("thresholds"),
                        "summary": {r: {p: v.get("summary", {}).get("net") for p, v in d.items()}
                                    for r, d in (run.result.get("backtest") or {}).items()}},
           "warnings": warnings, "test_evaluations": n_test, "duration_s": round(time.time() - t0, 1)}
    if save:
        d = run.rdir / "rebacktests" / rb_id
        d.mkdir(parents=True, exist_ok=True)
        (d / "result.json").write_text(json.dumps(res, default=_json_default, indent=1))
        table.to_csv(d / "summary.csv", index=False)
        for (name, role, part), df in trades.items():
            if len(df):
                df.to_parquet(d / f"trades_{_safe(name)}_{role}_{part}.parquet", index=False)
        res["dir"] = str(d)
        log(f"[rebacktest] saved {d}")
    for w in warnings:
        log(f"[rebacktest] WARNING: {w}")
    res["table"] = table
    return res


def rebacktest(exp_id: str, overrides: dict | None = None, name: str = "custom", **kw) -> dict:
    """One override set; see rebacktest_many."""
    return rebacktest_many(exp_id, {name: overrides or {}}, **kw)


def _safe(s: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_.=" else "_" for ch in s)[:60]


def _parse_set(items: list[str]) -> dict:
    out: dict = {}
    for it in items:
        k, _, v = it.partition("=")
        if not _:
            raise SystemExit(f"--set expects key=value, got {it!r}")
        try:
            val = json.loads(v)
        except json.JSONDecodeError:
            val = v
        cur = out
        ks = k.strip().split(".")
        for kk in ks[:-1]:
            cur = cur.setdefault(kk, {})
        cur[ks[-1]] = val
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Re-backtest a finished experiment with new backtest settings (no retraining)")
    ap.add_argument("experiment_id")
    ap.add_argument("--set", action="append", default=[], help="override, e.g. stop_mult=2  fees.taker_bps=0.45  (repeatable)")
    ap.add_argument("--variants", help="JSON file {name: {overrides}} to run several variants in one pass")
    ap.add_argument("--name", default="custom")
    ap.add_argument("--roles", default=None, help="comma list, or 'all' (default: model / combined)")
    ap.add_argument("--partitions", default="val,test")
    ap.add_argument("--no-save", action="store_true")
    a = ap.parse_args(argv)
    if a.variants:
        variants = json.loads(Path(a.variants).read_text())
        if a.set:
            variants = {k: _deep_merge(_parse_set(a.set), v) for k, v in variants.items()}
    else:
        variants = {a.name: _parse_set(a.set)}
    roles = None if a.roles is None else ("all" if a.roles == "all" else a.roles.split(","))
    r = rebacktest_many(a.experiment_id, variants, roles=roles, partitions=tuple(a.partitions.split(",")), save=not a.no_save)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(r["table"].to_string(index=False))


if __name__ == "__main__":
    main()
