"""Self-contained HTML research report ("Drop snapchart") + machine-readable metrics/config files.

The HTML embeds all charts as inline SVG and all CSS, so it stays readable without the app.
Output: lab/runs/<exp>/report/report.html, metrics.json, config.json, trades_*.csv
"""
from __future__ import annotations

import html
import json
import shutil
import time

import numpy as np
import pandas as pd

from . import config as C
from . import dataset as D
from . import svg

CSS = """
:root{--s1:#fcfcfb;--pg:#f9f9f7;--ink:#0b0b0b;--ink2:#52514e;--mut:#898781;--grid:#e1e0d9;--warn:#fab219;--crit:#d03b3b}
body{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;background:var(--pg);color:var(--ink);margin:0;padding:24px 32px;max-width:1240px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:17px;margin:28px 0 8px;border-bottom:1px solid var(--grid);padding-bottom:4px}
h3{font-size:14px;margin:16px 0 6px;color:var(--ink2)}
.meta{color:var(--ink2);font-size:13px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:12px}
.fig{background:var(--s1);border:1px solid rgba(11,11,11,.1);border-radius:6px;margin:0;padding:6px}.fig.wide{grid-column:1/-1}
.chart{width:100%;height:auto}.ct{font-size:13px;font-weight:600;fill:var(--ink)}.tk{font-size:10px;fill:var(--mut);font-variant-numeric:tabular-nums}
.al{font-size:11px;fill:var(--ink2)}.legend{font-size:12px;color:var(--ink2);padding:2px 8px}.legend span{margin-right:14px}
.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:4px;vertical-align:-1px}
table{border-collapse:collapse;font-size:12px;background:var(--s1);margin:6px 0}td,th{border:1px solid var(--grid);padding:3px 7px;text-align:right;font-variant-numeric:tabular-nums}
th{background:#f0efec;text-align:left}td.l{text-align:left}.cm td{text-align:center;min-width:90px}
.warn{background:#fff6e0;border-left:4px solid var(--warn);padding:8px 12px;font-size:13px;margin:6px 0}
.crit{background:#fdeaea;border-left:4px solid var(--crit);padding:8px 12px;font-size:13px;margin:6px 0}
.tag{display:inline-block;padding:1px 8px;border-radius:9px;font-size:11px;color:#fff;margin-left:6px}
.tag.train{background:#2a78d6}.tag.val{background:#eb6834}.tag.test{background:#1baf7a}
code,pre{font-size:11px;background:#f0efec;padding:1px 4px;border-radius:3px}pre{padding:8px;overflow:auto;max-height:340px}
.chart-empty{background:var(--s1);border:1px dashed var(--grid);padding:20px;font-size:12px;color:var(--mut)}
details{margin:6px 0}summary{cursor:pointer;color:var(--ink2);font-size:13px}
"""


def _f(v, d=4):
    if v is None:
        return "n/a"
    if isinstance(v, (int, np.integer)):
        return f"{v:,}"
    try:
        if not np.isfinite(v):
            return "n/a"
    except TypeError:
        return html.escape(str(v))
    return f"{v:,.{d}f}"


def _table(rows: list[dict], cols: list[str] | None = None, fmt=None, max_rows=400) -> str:
    if not rows:
        return "<p class='meta'>none</p>"
    cols = cols or list(rows[0])
    out = ["<table><tr>" + "".join(f"<th>{html.escape(c)}</th>" for c in cols) + "</tr>"]
    for r in rows[:max_rows]:
        out.append("<tr>" + "".join(
            f"<td class='l'>{html.escape(str(r.get(c)))}</td>" if isinstance(r.get(c), str) else f"<td>{_f(r.get(c), (fmt or {}).get(c, 4))}</td>"
            for c in cols) + "</tr>")
    out.append("</table>")
    if len(rows) > max_rows:
        out.append(f"<p class='meta'>{len(rows) - max_rows} more rows in the JSON files</p>")
    return "".join(out)


def _ts(ms):
    return pd.Timestamp(int(ms), unit="ms", tz="UTC").strftime("%Y-%m-%d %H:%M:%S")


def _date_fmt(span_ms):
    if span_ms > 3 * 86_400_000:
        return lambda v: pd.Timestamp(int(v), unit="ms", tz="UTC").strftime("%m-%d")
    return lambda v: pd.Timestamp(int(v), unit="ms", tz="UTC").strftime("%m-%d %H:%M")


def _trade_example(man, tr: pd.Series, title: str) -> str:
    pad = 120_000
    t0, t1 = int(tr["signal_t"]) - pad, int(tr["exit_t"]) + pad
    try:
        b = D.load_book_window(man, t0, t1)
    except Exception as e:  # noqa
        return f"<div class='chart-empty'>{html.escape(title)}: book unavailable ({html.escape(str(e))})</div>"
    rel = lambda v: (v - int(tr["entry_t"])) / 1000
    xs = [rel(v) for v in b["t"]]
    series = [{"name": "best bid", "x": xs, "y": b["bp"][:, 0].tolist(), "color": svg.SERIES[0]},
              {"name": "best ask", "x": xs, "y": b["ap"][:, 0].tolist(), "color": svg.SERIES[1]}]
    lng = tr.get("side", "short") == "long"
    marks = [{"name": f"entry {'buy' if lng else 'sell'} {tr['entry_vwap']:.2f} ({'long' if lng else 'short'})", "x": [rel(tr["entry_t"])], "y": [tr["entry_vwap"]], "color": "#0b0b0b"},
             {"name": f"exit {'sell' if lng else 'buy'} {tr['exit_vwap']:.2f} ({tr['exit_reason']})", "x": [rel(tr["exit_t"])], "y": [tr["exit_vwap"]], "color": svg.SERIES[2]}]
    tgt = {"name": f"target {tr['target_px']:.2f}", "x": [xs[0], xs[-1]], "y": [tr["target_px"]] * 2, "color": svg.GOOD, "dash": True}
    ser = series + [tgt]
    if np.isfinite(tr.get("stop_px", np.nan)):
        ser.append({"name": f"stop {tr['stop_px']:.2f}", "x": [xs[0], xs[-1]], "y": [tr["stop_px"]] * 2, "color": svg.CRIT, "dash": True})
    ser += marks
    sig = rel(tr["signal_t"])
    ser.append({"name": f"signal (score {tr['score']:.3f})", "x": [sig], "y": [tr.get("signal_ask", tr["signal_bid"]) if lng else tr["signal_bid"]], "color": svg.SERIES[4]})
    return svg.line_chart(ser, f"{title}: net {tr['net']:.3f} USD ({tr['ret_bps']:.2f} bps), held {tr['hold_s']:.0f}s",
                          "seconds from entry fill", "price", w=600, h=280, step=True)


def _rebacktest_rows(rdir, limit: int = 10) -> list[dict]:
    """Rows for the newest saved re-backtests of an experiment."""
    rows = []
    base = rdir / "rebacktests"
    for rp in (sorted(base.glob("rb_*/result.json"), reverse=True)[:limit] if base.exists() else []):
        try:
            res = json.loads(rp.read_text())
        except Exception:  # noqa
            continue
        for name, v in res.get("variants", {}).items():
            ov, btc = v.get("overrides") or {}, v.get("backtest") or {}
            for role, parts in v.get("results", {}).items():
                for part, r in parts.items():
                    s = r.get("summary", {})
                    rows.append({"re-backtest": res.get("rebacktest_id", rp.parent.name), "variant": name,
                                 "overrides": json.dumps(ov, sort_keys=True) if ov else "(none)", "model": role, "partition": part,
                                 "exit fill": btc.get("exit_fill", "market"),
                                 "maker bps": (btc.get("fees") or {}).get("maker_bps"),
                                 "threshold": (v.get("thresholds", {}).get(role) or {}).get("value"),
                                 "trades": s.get("trades"), "gross": s.get("gross"), "fees": s.get("fees"), "net": s.get("net"),
                                 "avg bps": s.get("avg_ret_bps"), "win rate": s.get("win_rate"), "max DD": s.get("max_drawdown"),
                                 "exits": " ".join(f"{k}:{c}" for k, c in (s.get("exit_reasons") or {}).items())})
    return rows


def build_report(eid: str) -> str:
    if not eid.replace("_", "").isalnum():
        raise ValueError("invalid experiment id")
    rdir = C.RUNS_DIR / eid
    R = json.loads((rdir / "result.json").read_text())
    out = rdir / "report"
    out.mkdir(exist_ok=True)
    cfg = R["config"]
    man = D.load_manifest(R["dataset"]["dataset_id"])
    parts = R["partitions"]
    span = parts[-1]["end_ms"] - parts[0]["start_ms"]
    xf = _date_fmt(span)
    h = []
    A = h.append
    A(f"<!doctype html><html><head><meta charset='utf-8'><title>{eid} report</title><style>{CSS}</style></head><body>")
    A(f"<h1>Research report — {html.escape(eid)}</h1>")
    A(f"<div class='meta'>Generated {pd.Timestamp.now(tz='UTC').strftime('%Y-%m-%d %H:%M:%S')} UTC · experiment created {R['created_utc'][:19]} UTC · "
      f"instrument {html.escape(cfg['dataset'].get('instrument', C.DEFAULT_INSTRUMENT))} (Hyperliquid) · all times UTC · all distances in basis points (bps) unless labelled</div>")
    A("<div class='crit'><b>Research artifact, not a trading system.</b> Results come from recorded L2 snapshots. A label hit is an "
      "observed opportunity in the recorded data, not an executable profit. The backtest cannot observe queue position, hidden "
      "liquidity, the price path between snapshots, or market impact beyond visible depth.</div>")
    if R.get("test_evaluations", 1) > 1:
        A(f"<div class='warn'>This test window has been evaluated <b>{R['test_evaluations']}</b> times on this dataset period. "
          "It is no longer an untouched holdout.</div>")
    # ---------------- summary
    m = R["classification"]["model"]
    bt = R["backtest"]["model"]
    ROLL = R.get("split_mode") == "rolling"
    SIDE = R.get("label_side", "fall")
    LBL = {"train": "train (in-sample)", "val": "development OOS", "test": "final holdout OOS"} if ROLL else {"train": "train", "val": "val", "test": "test"}
    A("<h2>Summary</h2>")
    if ROLL:
        ri = R["rolling"]
        A(f"<div class='info' style='background:#eaf2fc;border-left:4px solid #2a78d6;padding:8px 12px;font-size:13px'><b>Rolling-window retraining.</b> "
          f"{ri['n_trained']} of {ri['n_windows']} windows trained: train window {ri['train_s']}s ({ri['scheme']}), purge gap {ri['gap_s']}s "
          f"(H + embargo), non-overlapping test blocks of {ri['test_s']}s. In the tables below, 'development OOS' and 'final holdout OOS' pool "
          "every out-of-sample prediction from the test blocks before and after the holdout start. 'train' is in-sample (sampled from each "
          "window's training rows).</div>")
    rows = []
    for n in ("train", "val", "test"):
        c = m[n]
        b = bt.get(n, {}).get("summary", {})
        rows.append({"partition": LBL[n], "rows": c.get("n"), "prevalence": c.get("prevalence"), "ROC-AUC": c.get("roc_auc"), "PR-AUC": c.get("pr_auc"),
                     "precision@thr": c.get("precision"), "recall@thr": c.get("recall"), "trades": b.get("trades") if n != "train" else None,
                     "net USD": b.get("net") if n != "train" else None, "avg net bps": b.get("avg_ret_bps") if n != "train" else None})
    A(_table(rows))
    A(f"<p class='meta'>Model <b>{cfg['model']['type']}</b>, target {cfg['label']['target_bps']} bps, look-ahead H={cfg['label']['horizon_s']}s, "
      f"look-back {cfg['lookback_s']}s. " + (
          f"Entry threshold refit in every window from its inner-validation scores (median {R['thresholds']['model']:.5f}). "
          "Research selection = development OOS; final holdout shown separately.</p>" if ROLL else
          f"Entry threshold {R['thresholds']['model']:.5f} selected on <b>validation</b> "
          f"({R['threshold_selection']['mode']}). Research selection metrics = validation; test = final holdout (shown separately).</p>"))
    # ---------------- reproducibility
    A("<h2>Reproducibility</h2>")
    env = R["environment"]
    A(_table([{"item": k, "value": str(v)} for k, v in {
        "experiment_id": eid, "job_id": R["job_id"], "seed": R["seed"], "dataset_id": R["dataset"]["dataset_id"],
        "dataset fingerprint (raw file identity)": R["dataset"]["fingerprint"], "prep versions": R["dataset"]["versions"],
        "cache keys": R["dataset"]["keys"], "code": R["code"], "python": env["python"], "platform": env["platform"],
        "device used": env["device"], "gpu": env.get("gpu"), "packages": env["packages"], "duration_s": R["duration_s"]}.items()]))
    A(f"<p class='meta'>{html.escape(R['reproducibility'])}</p>")
    # ---------------- data
    A("<h2>Dataset coverage and quality</h2>")
    dq = R["dataset"]
    A(f"<p class='meta'>Period {dq['period']['start']} → {dq['period']['end']} (UTC, end exclusive); {len(dq['days'])} day(s) with data; "
      f"missing days: {', '.join(dq['missing_days']) or 'none'}. {R['rows']['rows_in_period']:,} decision rows in period, "
      f"{R['rows']['usable']:,} usable. Exclusions: {html.escape(json.dumps(R['rows']['excluded']))}.</p>")
    A(f"<p class='meta'>Decision sampling: {man['config']['sampling']} every {man['config']['sample_step_s']}s on the "
      f"{man['config']['clock']} clock; max tolerated snapshot gap {man['config']['quality']['max_gap_s']}s; stale-book limit "
      f"{man['config']['quality']['stale_s']}s. Raw book data are full 20-level snapshots (no incremental updates).</p>")
    A(_table([{"check": k, "count": v} for k, v in dq["quality_totals"].items()]))
    for w in dq.get("warnings", []):
        A(f"<div class='warn'>{html.escape(w)}</div>")
    pdays = dq["per_day"]
    if pdays:
        A("<div class='grid'>")
        A(svg.bar_chart([p["day"][5:] for p in pdays], [p["median_interval_s"] for p in pdays], "Median snapshot interval per day (s)", "seconds"))
        A(svg.bar_chart([p["day"][5:] for p in pdays], [p["max_interval_s"] for p in pdays], "Largest snapshot gap per day (s)", "seconds", color=svg.SERIES[1]))
        A("</div>")
        A(f"<details><summary>Per-day quality table</summary>{_table(pdays)}</details>")
    # ---------------- split
    if ROLL:
        ri = R["rolling"]
        A("<h2>Rolling-window retraining (original repo scheme, made valid)</h2>")
        A(_table([{"original repo (model_fitting.ipynb)": a, "this run": b} for a, b in [
            ("train last 1800 s, test next 10 s, step 10 s (99.4% window overlap)",
             f"train {ri['train_s']} s ({ri['scheme']}), test block {ri['test_s']} s >= H, step = one block (no overlapping test blocks)"),
            ("no gap: the last 600 s of training labels look into the test block",
             f"purge gap {ri['gap_s']} s = H + embargo: every training / inner-validation label window closes before the next stage"),
            ("GridSearchCV(cv=5) KFold inside the window (trains on the future)",
             f"chronological, purged inner validation = last {ri['inner_val_frac']:.0%} of each window (early stopping, calibration, threshold)"),
            ("per-10-s-block accuracy / F1 (F1 = 0 when a block has no positives)",
             "all out-of-sample predictions pooled before metrics; per-window AUC shown only as a stability diagnostic"),
            ("no naive baseline", "dummy prior, logistic regression and causal last-observable-label persistence baselines on the same windows"),
            ("one morning, no holdout", f"final holdout from {ri['holdout_start'] or 'n/a'} reported separately from development")]]))
        A(svg.split_diagram([p | {"name": {"train": "first train", "val": "dev OOS", "test": "holdout"}[p["name"]]} for p in parts]))
        wins = [w for w in ri["windows"] if "skipped" not in w]
        if wins:
            A("<div class='grid'>")
            A(svg.line_chart([{"name": "per-window test AUC", "x": [w["test_start"] for w in wins], "y": [w.get("test_auc") for w in wins]}],
                             f"Per-window out-of-sample ROC-AUC (diagnostic; {ri['auc_windows_above_half']}/{ri['auc_windows_defined']} windows > 0.5)",
                             "", "AUC", xfmt=_date_fmt(wins[-1]["test_start"] - wins[0]["test_start"] + 1), hline=0.5))
            A(svg.line_chart([{"name": "test-block prevalence", "x": [w["test_start"] for w in wins], "y": [w.get("test_prevalence") for w in wins]},
                              {"name": "signal rate", "x": [w["test_start"] for w in wins],
                               "y": [w["signals"] / w["test_rows"] if w.get("test_rows") else None for w in wins]}],
                             "Prevalence and signal rate per test block", "", "rate", xfmt=_date_fmt(wins[-1]["test_start"] - wins[0]["test_start"] + 1)))
            A("</div>")
        cols = ["window", "segment", "train_start_utc", "test_start_utc", "test_end_utc", "train_rows", "train_pos", "val_rows", "test_rows",
                "test_pos", "threshold", "signals", "test_auc", "test_pr_auc", "precision", "best_iteration", "fit_s", "skipped"]
        A(f"<details><summary>Per-window table ({len(ri['windows'])} windows)</summary>"
          f"{_table([{c: w.get(c) for c in cols} for w in ri['windows']], cols)}</details>")
        A(f"<p class='meta'>Learned preprocessing (imputer, scaler, class weights, calibration, threshold) is refit inside every window, "
          f"on that window's training or inner-validation rows only. Trades are simulated per test block and never cross the block's end. "
          f"Model artifacts, training history and feature importance in this report come from the <b>last</b> window.</p>")
    else:
        A("<h2>Chronological split, purging and embargo</h2>")
        A(svg.split_diagram(parts))
        A(_table([{k: p[k] for k in ("name", "start", "end", "rows", "positives", "purged")} for p in parts]))
    if not ROLL:
        A(f"<p class='meta'>Samples whose label window (t, t+H] plus the {R['embargo_s']}s embargo reaches the next partition are purged. "
      "Causal features may use past context across a boundary, because that context would have been available live. The imputer, "
      "scaler, calibration, class weights, regime cut-offs and threshold are fitted on train or validation only.</p>")
    if R.get("walk_forward") and not ROLL:
        A("<h3>Walk-forward folds (inside train+validation; test untouched)</h3>" + _table(R["walk_forward"]))
    # ---------------- label
    A("<h2>Label definition and class balance</h2>")
    LK = cfg["label"].get("kind", "touch")
    if LK == "bracket":
        km = cfg["label"].get("stop_mult")
        A(f"<p><b>Bracket label (this run):</b> y<sub>t</sub> = 1 only if the take-profit d = {cfg['label']['target_bps']} bps away is "
          f"reached <b>before</b> the stop ({'none' if km is None else f'{km}× d'}) within H = {cfg['label']['horizon_s']} s. Short: "
          "reference b<sub>t</sub>, trigger = best ask; long: reference a<sub>t</sub>, trigger = best bid. Stop-first and timeouts are 0. "
          "This is the bracket the backtest trades; the backtest additionally applies latency, depth-walked fills and funding. "
          "The touch definitions below are kept for comparison."
          + (f" Decisions: one every {cfg['decision_step_s']} s." if cfg.get("decision_step_s") else "") + "</p>")
        lo = R["label"].get("outcomes") or {}
        rows = [{"side": s2, "target first (y=1)": lo[s2]["tp"], "stop first": lo[s2]["sl"], "timeout": lo[s2]["timeout"],
                 "touch prevalence": lo[s2]["touch_prevalence"], "touch=1 that were stop-first": lo[s2]["touch_positives_stop_first"],
                 "mean gross bps (all rows)": lo[s2]["mean_gross_bps_all_rows"]} for s2 in ("fall", "rise") if s2 in lo]
        if rows:
            A(_table(rows, fmt={c: 4 for c in rows[0] if c != "side"}))
            A(f"<p class='meta'>Both sides target-first on the same row: {lo.get('both_tp_rate', 0):.4%} (touch label: "
              f"{lo.get('touch_both_rate', 0):.4%}). Break-even precision for the trades taken ≈ "
              f"{(lo.get('breakeven_precision') or float('nan')):.1%} (fees and slippage included, timeouts ignored).</p>")
    if SIDE in ("rise", "both"):
        A(f"<p><b>Rise label (long opportunity):</b> y<sub>t</sub> = 1 if max<sub>t &lt; u ≤ t+H</sub> b<sub>u</sub> &gt; a<sub>t</sub>·(1 + d/10,000) "
          f"(strict). This mirrors the fall label: a long bought at the ask could have been sold at the bid d bps higher. "
          f"Both labels share the same validity rules and rows.</p>")
    if SIDE == "rise":
        A("<p class='meta'>This experiment models the <b>rise</b> label only. The fall definition below is shown for reference.</p>")
    A(f"<p><b>Fall label (short opportunity):</b> y<sub>t</sub> = 1 if min<sub>t &lt; u ≤ t+H</sub> a<sub>u</sub> &lt; b<sub>t</sub>·(1 − d/10,000), with d = {cfg['label']['target_bps']} bps and "
      f"H = {cfg['label']['horizon_s']} s. Here a<sub>u</sub> is the best ask of each valid recorded snapshot, b<sub>t</sub> is the best bid at t, and "
      "the inequality is strict. Windows with gaps longer than the tolerance, a stale book at t, or truncation at the data or period end are "
      "<b>excluded</b>, not labelled 0. Reading: a short sold at the bid could have been covered by buying at the ask d bps lower.</p>")
    if SIDE == "both":
        A(_table([{"partition": LBL.get(k, k), "fall prevalence": (v or {}).get("fall"), "rise prevalence": (v or {}).get("rise")}
                  for k, v in R["label"]["prevalence"].items()], fmt={"fall prevalence": 5, "rise prevalence": 5}))
    else:
        A(_table([{"partition": LBL.get(k, k), f"positive prevalence ({SIDE})": v} for k, v in R["label"]["prevalence"].items()],
                 fmt={f"positive prevalence ({SIDE})": 5}))
    # ---------------- direction (fall + rise)
    if SIDE == "both" and R.get("direction"):
        dr = R["direction"]
        cc = dr["combine"]
        A("<h2>Fall + rise combination and direction diagnostics</h2>")
        A(f"<p class='meta'>Two models of the same type ({cfg['model']['type']}) were trained on identical rows and splits: a <b>fall</b> model "
          f"(short opportunity) and a <b>rise</b> model (long opportunity). Combination rule: <b>{cc['rule']}</b>. Each side's threshold is the top "
          f"{cc['top_quantile']:.0%} of its validation scores"
          + (f"; volatility gate at the {cc['vol_gate_quantile']:.0%} validation quantile of max(p_fall, p_rise)" if cc["rule"] == "difference" and cc["vol_gate_quantile"] else "")
          + (f"; restricted to {cc['sides']}" if cc["sides"] != "both" else "") + ".</p>")
        A(_table([{"rule": "exclusive", "meaning": "short if only the fall model fires, long if only the rise model fires, skip if both fire"},
                  {"rule": "difference", "meaning": "direction score logit(p_fall) - logit(p_rise): short in its top validation tail, long in its bottom tail"},
                  {"rule": "stronger", "meaning": "if both fire, take the side whose score is further above its own threshold (validation-quantile units)"}]))
        rows = []
        for n in ("val", "test"):
            d = dr["diagnostics"].get(n) or {}
            rows.append({"partition": LBL[n], "rows": d.get("n"), "fall prev.": d.get("prev_fall"), "rise prev.": d.get("prev_rise"),
                         "both targets hit": d.get("both_hit_rate"), "fall fires": d.get("fall_fire_rate"), "rise fires": d.get("rise_fire_rate"),
                         "both fire": d.get("both_fire_rate"), "both-fire share of fires": d.get("both_fire_share_of_fires"),
                         "score corr": d.get("score_corr"), "one-sided rows": d.get("one_side_rows"), "direction AUC": d.get("direction_auc"),
                         "excl. short precision": d.get("exclusive_short_precision"), "excl. short wrong-side": d.get("exclusive_short_wrong_side_rate"),
                         "excl. long precision": d.get("exclusive_long_precision"), "excl. long wrong-side": d.get("exclusive_long_wrong_side_rate"),
                         "combined shorts": d.get("combined_shorts"), "combined longs": d.get("combined_longs")})
        A(_table(rows))
        A("<p class='meta'><b>How to read this.</b> Each model's own AUC mostly measures <i>whether</i> a d-bps move happens, which is "
          "largely volatility. The <b>direction AUC</b> is computed only on rows where exactly one of the two targets was hit, using "
          "logit(p_fall) − logit(p_rise). 0.5 means no skill at telling a fall from a rise. A high 'both fire' share means the two models "
          "flag the same volatile moments. 'Wrong-side' is how often an exclusive signal's opposite target was the one actually hit.</p>")
        dw = [w for w in dr.get("windows", []) if "skipped" not in w and w.get("direction_auc") is not None]
        if dw:
            A(svg.line_chart([{"name": "direction AUC", "x": [w["test_start"] for w in dw], "y": [w["direction_auc"] for w in dw]}],
                             "Direction AUC per rolling window", "", "AUC", xfmt=_date_fmt(dw[-1]["test_start"] - dw[0]["test_start"] + 1), hline=0.5))
    # ---------------- features & model
    A("<h2>Features</h2>")
    A(_table([{"group": k, "description": v} for k, v in R["feature_groups"].items()]))
    A(f"<details><summary>{len(R['features'])} features used (all causal: computed from data at or before t)</summary><p class='meta'>{html.escape(', '.join(R['features']))}</p></details>")
    if R.get("sequence"):
        A(f"<p class='meta'>Sequence input: {R['sequence']['seq_len']} steps at an effective {R['sequence']['resolution_s']}s resolution "
          f"(base grid {R['sequence']['base_resolution_s']}s), {R['sequence']['channels']} channels including a stale/missing mask, "
          f"~{R['sequence']['approx_batch_mb']} MB per batch.</p>")
    A("<h2>Models and hyperparameters</h2>")
    for role, mm in R["models"].items():
        if SIDE == "both" and role == "model":
            continue
        prob = "calibrated probability" if mm["calibrated_probability"] else "score (NOT a calibrated probability)"
        A(f"<h3>{role}: {mm['type']} — output: {prob}; calibration: {mm['calibration']}; fit {mm['fit_seconds'] if mm['fit_seconds'] is not None else 'n/a'}s on {mm['device']}</h3>")
        A(_table([{"param": k, "value": str(v)} for k, v in mm["params"].items()]) if mm["params"] else "<p class='meta'>no hyperparameters</p>")
        diag = {k: v for k, v in mm["diagnostics"].items() if k not in ("coefficients",)}
        if diag:
            A(f"<details><summary>diagnostics</summary><pre>{html.escape(json.dumps(diag, indent=1, default=str))[:6000]}</pre></details>")
    # ---------------- training history
    mh = R["models"]["model"]["history"]
    if mh:
        A("<h2>Training history</h2><div class='grid'>")
        xk = "epoch" if "epoch" in mh[0] else "iter"
        keys = [k for k in mh[0] if k not in (xk, "seconds", "gpu_mem_mb")]
        loss_k = [k for k in keys if "logloss" in k]
        other = [k for k in keys if k not in loss_k]
        if loss_k:
            A(svg.line_chart([{"name": k, "x": [r[xk] for r in mh], "y": [r.get(k) for r in mh]} for k in loss_k[:3]],
                             "Log loss by " + xk, xk, "log loss"))
        if other:
            A(svg.line_chart([{"name": k, "x": [r[xk] for r in mh], "y": [r.get(k) for r in mh]} for k in other[:3]],
                             "Other metrics by " + xk, xk, ""))
        A("</div>")
    # ---------------- classification
    A("<h2>Classification metrics</h2>")
    roles = [r for r in R["classification"] if not (SIDE == "both" and r == "model")]
    for n in ("train", "val", "test"):
        A(f"<h3>{LBL[n]} <span class='tag {n}'>{n}</span></h3>")
        rows = []
        for r in roles:
            c = R["classification"][r][n]
            rows.append({"model": r, "n": c.get("n"), "prevalence": c.get("prevalence"), "majority acc": c.get("majority_baseline_acc"),
                         "accuracy": c.get("accuracy"), "balanced acc": c.get("balanced_accuracy"), "precision": c.get("precision"),
                         "recall": c.get("recall"), "F1": c.get("f1"), "ROC-AUC": c.get("roc_auc"), "PR-AUC": c.get("pr_auc"),
                         "log loss": c.get("log_loss"), "Brier": c.get("brier"), "Brier(prior)": c.get("brier_prior"), "threshold": c.get("threshold")})
        A(_table(rows))
    A("<p class='meta'>Precision, recall, F1 and the confusion matrices use each model's validation-chosen threshold. "
      "'n/a' means the metric is undefined for that slice (for example, a single class, or no predicted positives). Log loss and Brier are "
      "shown only for outputs that are probabilities.</p>")
    A("<div class='grid'>")
    for n in ("val", "test"):
        A(f"<div><h3>Confusion matrix — model, {LBL[n]} <span class='tag {n}'>{n}</span></h3>{svg.confusion(m[n].get('confusion'))}</div>")
    A("</div><div class='grid'>")
    for n in ("val", "test"):
        cur = [{"name": f"{r}", "x": R["classification"][r][n]["curves"].get("roc", {}).get("fpr", []),
                "y": R["classification"][r][n]["curves"].get("roc", {}).get("tpr", [])} for r in roles if r != "baseline_dummy"]
        A(svg.line_chart(cur, f"ROC — {n}", "false positive rate", "true positive rate", diag=True, xlim=(0, 1), ylim=(0, 1)))
        cur = [{"name": f"{r}", "x": R["classification"][r][n]["curves"].get("pr", {}).get("recall", []),
                "y": R["classification"][r][n]["curves"].get("pr", {}).get("precision", [])} for r in roles if r != "baseline_dummy"]
        A(svg.line_chart(cur, f"Precision–recall — {n} (dashed = prevalence)", "recall", "precision", xlim=(0, 1),
                         hline=m[n].get("prevalence")))
    for n in ("val", "test"):
        cal = m[n]["calibration"]
        A(svg.line_chart([{"name": "model", "x": [c["mean_score"] for c in cal], "y": [c["observed_rate"] for c in cal]}],
                         f"Calibration (equal-count bins) — {n}", "mean predicted score", "observed positive rate", diag=True))
        th = m[n]["thresholds"]
        A(svg.line_chart([{"name": "precision", "x": [c["threshold"] for c in th], "y": [c["precision"] for c in th]},
                          {"name": "recall", "x": [c["threshold"] for c in th], "y": [c["recall"] for c in th]}],
                         f"Precision / recall vs threshold — {n}", "threshold (val quantiles)", ""))
    A("</div>")
    A("<h3>Threshold analysis (thresholds = validation score quantiles)</h3>")
    for n in ("val", "test"):
        A(f"<p class='meta'>{n}</p>" + _table(m[n]["thresholds"]))
    # ---------------- by period / regime
    A("<h2>Performance by time period and regime</h2>")
    for n in ("val", "test"):
        bd = m[n]["by_day"]
        A("<div class='grid'>")
        A(svg.bar_chart([b["group"][5:] for b in bd], [b["roc_auc"] for b in bd], f"ROC-AUC by day — {n} (blank = undefined)", "AUC"))
        A(svg.bar_chart([b["group"][5:] for b in bd], [b["prevalence"] for b in bd], f"Positive prevalence by day — {n}", "rate", color=svg.SERIES[1]))
        A("</div>")
        A(f"<details><summary>{n}: by week / volatility regime (train-fitted terciles) / session</summary>"
          f"{_table(m[n]['by_week'])}{_table(m[n]['by_regime'])}{_table(m[n]['by_session'])}</details>")
    # ---------------- importance
    imp = R["models"]["model"].get("importance")
    if imp:
        A("<h2>Feature importance</h2>")
        items = list(imp.items())[:25]
        A(svg.bar_chart([k for k, _ in items], [v for _, v in items], "Top features (model-native importance; gain for trees)", "", w=900, h=300))
        A("<p class='meta'>Native importance shows what the fitted model used, not causal effect. Correlated features share credit.</p>")
    # ---------------- trading
    btc = R["resolved_backtest"]
    A("<h2>Trading rules and execution assumptions</h2>")
    A(_table([{"setting": k, "value": str(v)} for k, v in {
        "direction": {"fall": "SHORT: sell into bids (taker) at entry, buy back to cover (see exit fill)",
                      "rise": "LONG: buy from asks (taker) at entry, sell to exit (see exit fill)",
                      "both": "SHORT on fall signals and LONG on rise signals, combined by the rule above; one shared position limit"}[SIDE],
        "entry threshold": f"{R['thresholds']['model']:.5f} ({R['threshold_selection']['mode']}, chosen on validation)",
        "target distance (bps)": btc["target_bps"], "stop distance": "none" if btc["stop_mult"] is None else f"{btc['stop_mult']}x target = {btc['stop_mult'] * btc['target_bps']:.2f} bps",
        "time exit (s)": btc["time_exit_s"], "label look-ahead H (s)": cfg["label"]["horizon_s"],
        "reference price": btc["reference"], "exit trigger price": btc["trigger"] + (" (depth-walked executable exit VWAP for the position size: asks for a short, bids for a long)"
                                                if btc["trigger"] == "vwap" else " (best ask for a short, best bid for a long)"),
        "target/stop exit fill": {"exact": "exact barrier price (resting bracket; no exit latency/slippage, optimistic for stops); target maker fee, stop taker",
                                  "limit": "take-profit = resting limit at the target price (fills when traded through, maker fee); stop = market order after exit latency, depth-walked (taker)",
                                  }.get(btc.get("exit_fill", "market"), "market order after exit latency, depth-walked (taker fee)"),
        "entry book": ("next snapshot after signal + latency (no look-ahead)" if btc.get("entry_book", "asof") == "next"
                       else "as-of snapshot (legacy; can be the stale snapshot the signal saw)"),
        "latency entry / exit (ms)": f"{btc['latency_entry_ms']} / {btc['latency_exit_ms']}", "size per trade": (f"${btc['size']:,.2f} notional (USD)" if btc.get("size_unit") == "usd" else f"{btc['size']} contracts"),
        "partial fills": btc["partial_fills"], "extra slippage per side (bps, on top of observed book impact)": btc["extra_slippage_bps"],
        "taker fee per side (bps)": btc["fees"]["taker_bps"],
        "maker fee per side (bps, limit take-profit exits)": (btc["fees"].get("maker_bps") if btc.get("exit_fill", "market") != "market" else "n/a (market exits)"),
        "fee source": btc["fees"]["source"], "fee as-of": btc["fees"]["as_of"],
        "fee note": btc["fees"]["note"], "funding": "included (hourly, last recorded rate)" if btc["include_funding"] else "excluded",
        "max concurrent positions": btc["max_positions"], "cooldown after exit (s)": btc["cooldown_s"], "min gap between entries (s)": btc.get("min_entry_gap_s", 0), "execution": "taker entries; " + ("maker take-profit, taker stop / time exits" if btc.get("exit_fill", "market") != "market" else "taker exits"),
    }.items()]))
    if btc["time_exit_s"] != cfg["label"]["horizon_s"]:
        A(f"<div class='warn'>The evaluation horizon (time exit {btc['time_exit_s']}s) differs from the labelling horizon (H = {cfg['label']['horizon_s']}s).</div>")
    rt = 2 * btc["fees"]["taker_bps"] + 2 * btc["extra_slippage_bps"]
    ms = R.get("median_spread_bps")
    lim = btc.get("exit_fill", "market") != "market"
    mk = btc["fees"].get("maker_bps")
    mk = btc["fees"]["taker_bps"] if mk is None else mk
    rt_txt = (f"{btc['fees']['taker_bps'] + mk + btc['extra_slippage_bps']:.2f} bps on target exits (taker entry + maker limit), "
              f"{rt:.2f} bps on stop / time exits" if lim else f"{rt:.2f} bps")
    A(f"<p class='meta'>Round-trip fees plus configured extra slippage: {rt_txt}. Median quoted spread: {_f(ms, 3)} bps. Target: {btc['target_bps']} bps. "
      "Event order per trade: the signal at t is sent and arrives at t+latency. It fills against the book as of arrival. Each later snapshot is "
      "checked for target, then stop, using the executable cover price, with time exit as the fallback. "
      + ("The take-profit is a resting limit order at the target price, live from entry fill + exit latency; it fills at exactly "
         "the target price at the first snapshot whose executable price is through the target (touching is not enough), with the "
         "maker fee and no slippage. Stops and time exits are market orders that arrive after the exit latency and walk the book. "
         if btc.get("exit_fill") == "limit" else "")
      + ("Target and stop exits close at exactly the target / stop price at the trigger snapshot (resting bracket: no exit latency, no "
         "depth walk, no extra slippage on the exit leg; optimistic for stops, which in reality gap through). Time exits are market orders "
         "that arrive after the exit latency and walk the book. " if btc.get("exit_fill") == "exact" else
         "" if btc.get("exit_fill") == "limit" else
         "The exit order arrives after the exit latency and walks the exit side of the book, so the exit price can differ from the target "
         "/ stop price (latency and gap-through slippage). ")
      + "Moves between snapshots are unobserved. A trade is skipped if its latest possible exit falls past the partition end.</p>")
    A("<h2>Backtest results</h2>")
    rows = []
    for role, d in R["backtest"].items():
        if SIDE == "both" and role == "model":
            continue
        for n in ("val", "test"):
            if n not in d:
                continue
            s = d[n]["summary"]
            rows.append({"model": role, "partition": n, "trades": s.get("trades"), "gross (touch)": s.get("gross_touch"),
                         "gross": s.get("gross"), "book impact": s.get("impact"), "extra slip": s.get("extra_slippage"),
                         "fees": s.get("fees"), "funding": s.get("funding"), "net": s.get("net"), "turnover": s.get("turnover"),
                         "win rate": s.get("win_rate"), "avg bps": s.get("avg_ret_bps"), "median bps": s.get("median_ret_bps"),
                         "profit factor": s.get("profit_factor"), "max DD": s.get("max_drawdown"), "exposure": s.get("exposure_frac"),
                         "avg hold s": s.get("avg_hold_s"), "losing streak": s.get("longest_losing_streak"),
                         "daily Sharpe (ann.)": s.get("daily_sharpe_ann"),
                         **({"short trades": (s.get("by_side") or {}).get("short", {}).get("trades"),
                             "short net": (s.get("by_side") or {}).get("short", {}).get("net"),
                             "long trades": (s.get("by_side") or {}).get("long", {}).get("trades"),
                             "long net": (s.get("by_side") or {}).get("long", {}).get("net")} if SIDE == "both" else {})})
    for n, s in R.get("random_entry_control", {}).items():
        rows.append({"model": "random direction, same entry times" if SIDE == "both" else "random entries (same count)", "partition": n, "trades": s.get("trades"), "gross": s.get("gross"),
                     "fees": s.get("fees"), "net": s.get("net"), "win rate": s.get("win_rate"), "avg bps": s.get("avg_ret_bps")})
    A(_table(rows, fmt={"exposure": 4}))
    A("<p class='meta'>All PnL is in USD for the configured size. 'gross (touch)' uses best bid and ask. 'gross' uses depth-walked fills, so "
      "book impact = gross(touch) − gross. Net = gross − extra slippage − fees + funding. The daily Sharpe uses calendar-day PnL with no-trade "
      "days counted as 0, annualised by √365 (24/7 market). It is very noisy over short periods.</p>")
    for n in ("val", "test"):
        s = bt.get(n, {})
        if not s:
            continue
        A(f"<p class='meta'>{n}: exits {html.escape(json.dumps(s['summary'].get('exit_reasons', {})))}; skipped signals "
          f"{html.escape(json.dumps(s['skipped']))}; candidates {s['candidates']}</p>")
    A("<div class='grid'>")
    for n in ("val", "test"):
        e = bt.get(n, {}).get("equity", {})
        if e and e["t"]:
            A(svg.line_chart([{"name": "net equity", "x": e["t"], "y": e["equity"]}, {"name": "gross equity", "x": e["t"], "y": e["gross"]}],
                             f"Equity curve — {n} (USD)", "", "USD", xfmt=_date_fmt(e["t"][-1] - e["t"][0] + 1), hline=0, step=True))
            A(svg.line_chart([{"name": "drawdown", "x": e["t"], "y": e["drawdown"], "color": svg.SERIES[1]}], f"Drawdown — {n} (USD)", "", "USD",
                             xfmt=_date_fmt(e["t"][-1] - e["t"][0] + 1), step=True))
    A("</div>")
    examples = []
    A("<div class='grid'>")
    for n in ("val", "test"):
        p = rdir / f"trades_model_{n}.parquet"
        if p.exists():
            tr = pd.read_parquet(p)
            tr.to_csv(out / f"trades_model_{n}.csv", index=False)
            A(svg.histogram(tr["ret_bps"].tolist(), f"Net trade return distribution — {n} (bps)", "bps", vline=0))
            A(svg.histogram(tr["hold_s"].tolist(), f"Holding time — {n} (s)", "seconds"))
            if n == "test" or not examples:
                pass
            tr["day"] = pd.to_datetime(tr["exit_t"], unit="ms", utc=True).dt.strftime("%Y-%m-%d")
            dd = tr.groupby("day")["net"].sum()
            A(svg.bar_chart([d[5:] for d in dd.index], dd.tolist(), f"Net PnL by day — {n} (USD)", "USD", signed=True))
            if len(dd) > 14:
                wk = tr.groupby(pd.to_datetime(tr["exit_t"], unit="ms", utc=True).dt.strftime("%G-W%V"))["net"].sum()
                A(svg.bar_chart(list(wk.index), wk.tolist(), f"Net PnL by ISO week — {n} (USD)", "USD", signed=True))
            examples.append((n, tr))
    A("</div>")
    # ---------------- sensitivity
    if R.get("sensitivity"):
        A("<h2>Cost and latency sensitivity (model, same threshold)</h2><div class='grid'>")
        for n, rows in R["sensitivity"].items():
            A(svg.bar_chart([r["variant"] for r in rows], [r["net"] for r in rows], f"Net PnL by variant — {n} (USD)", "USD", signed=True, w=600, h=280))
        A("</div>")
        for n, rows in R["sensitivity"].items():
            A(f"<p class='meta'>{n}</p>" + _table(rows))
    # ---------------- saved re-backtests
    rbs = _rebacktest_rows(rdir)
    if rbs:
        A("<h2>Saved re-backtests (no retraining)</h2><p class='meta'>Re-runs of the trading simulation on this experiment's saved "
          "out-of-sample scores with changed backtest settings (newest 10). 'exit fill' = how target/stop exits are priced: "
          "market = taker order after the exit latency, walking the book; exact = exactly the target/stop price (best case). "
          "Compare variants on val; a test row chosen after looking at it is no longer a clean holdout.</p>")
        A(_table(rbs, fmt={"threshold": 5}))
    # ---------------- example trades
    if examples:
        A("<h2>Example trades</h2><p class='meta'>Best and worst trades by net PnL (the test set where available). Lines are recorded best bid and ask "
          "snapshots. Points mark the signal, the entry fill (VWAP) and the exit fill. Dashed lines are the target and stop.</p><div class='grid'>")
        n, tr = examples[-1]
        tr = tr.sort_values("net")
        picks = [("Best trade", tr.iloc[-1]), ("Second-best trade", tr.iloc[-2] if len(tr) > 2 else None),
                 ("Worst trade", tr.iloc[0]), ("Second-worst trade", tr.iloc[1] if len(tr) > 2 else None)]
        for title, row in picks:
            if row is not None:
                A(_trade_example(man, row, f"{title} ({n})"))
        A("</div>")
    # ---------------- limitations
    A("<h2>Limitations, leakage checks and warnings</h2>")
    for w in R["warnings"]:
        A(f"<div class='warn'>{html.escape(str(w))}</div>")
    lim = [
        "The raw data are periodic 20-level snapshots (~0.5 s until mid-June 2026, ~5.4 s afterwards), not tick-by-tick updates. Barrier "
        "crossings between snapshots are invisible, and the snapshot cadence sets the effective resolution of labels and exits."
        + (f" {cfg['dataset']['instrument']}: {C.INSTRUMENTS[cfg['dataset']['instrument']]['book_note']}."
           if C.INSTRUMENTS.get(cfg['dataset'].get('instrument', C.DEFAULT_INSTRUMENT), {}).get('book_note') else ""),
        "Executable prices come from visible 20-level depth only. Queue position, hidden liquidity, other traders' reactions and our own impact "
        "on later snapshots are not modelled.",
        "Timestamps are the collector's receive time by default (what was knowable), which lags the exchange time by about 0.4–1.2 s.",
        "Funding is approximated as hourly settlement at the last recorded rate times entry notional.",
        "Fee rates are configurable assumptions. Check them against your account before drawing conclusions.",
        "Leakage controls: features use data at or before t only (unit-tested). Labels use (t, t+H]. Training and validation samples whose "
        "label windows reach later partitions are purged, plus an embargo. Preprocessing, calibration and thresholds are fitted on train or "
        "validation only. The forward rise and drop ratios saved with the predictions are diagnostics, never features.",
        "The US-session flag uses fixed UTC hours (13:30–20:00), which matches US daylight time only.",
    ]
    A("<ul>" + "".join(f"<li class='meta'>{html.escape(x)}</li>" for x in lim) + "</ul>")
    A(f"<details><summary>Full resolved configuration</summary><pre>{html.escape(json.dumps(cfg, indent=1))}</pre></details>")
    A("</body></html>")
    (out / "report.html").write_text("".join(h), encoding="utf-8")
    shutil.copy(rdir / "metrics.json", out / "metrics.json")
    shutil.copy(rdir / "config.json", out / "config.json")
    (out / "result.json").write_text((rdir / "result.json").read_text())
    return str(out / "report.html")
