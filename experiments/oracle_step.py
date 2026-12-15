"""Perfect-signal oracle at a different decision step: rebuild bracket labels on a finer grid (same dataset,
label, rolling windows, backtest) and trade every y=1 row. Also degraded precision variants.
Usage: oracle_step.py exp_id step_s [step_s ...]"""
import sys
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from hftlab import rebacktest as RB, backtest as BT, dataset as D

eid, steps = sys.argv[1], [int(s) for s in sys.argv[2:]]
run = RB._Run(eid)
cfg = run.cfg
wins = run.result["rolling"]["windows"]
c = {"real": RB.resolve_overrides(cfg, {}), "fee0": RB.resolve_overrides(cfg, {"fees": {"taker_bps": 0.0}})}
rng = np.random.default_rng(0)
for step in steps:
    d = D.load_dataset(run.man, cfg.label.target_bps, cfg.label.horizon_s, cfg.lookback_s, side=cfg.label.side,
                       kind=cfg.label.kind, stop_mult=cfg.label.stop_mult, decision_step_s=step)
    t = d["t"]; win = np.full(len(t), -1); seg = np.full(len(t), "", object)
    for w in wins:
        m = (t >= w["test_start"]) & (t < w["test_end"]); win[m] = w["window"]; seg[m] = w["segment"]
    k = win >= 0
    run.pred = pd.DataFrame({"t": t[k], "bid": d["bid"][k], "ask": d["ask"][k], "y": d["y"][k]})
    run.pname = np.where(seg[k] == "dev", "val", "test"); run.block = win[k]
    y = run.pred["y"].to_numpy().astype(int); side = np.full(len(y), -1, np.int8)
    thr = {b: 0.5 for b in run.block_end}
    for part in ("val", "test"):
        m = run.pname == part
        pos, neg = np.where(m & (y == 1))[0], np.where(m & (y == 0))[0]
        for p in (1.0, 0.7, 0.6, 0.5):
            s = (m & (y == 1)).astype(float)
            kk = min(len(neg), int(len(pos) * (1 - p) / p)); s[rng.choice(neg, kk, replace=False)] = 1.0
            rr = run.backtest(s, side, thr, part, c if p == 1.0 else {"real": c["real"]})
            for n, r in rr.items():
                su = BT.summarize(r["trades"], *run.bounds[part])
                ndays = (run.bounds[part][1] - run.bounds[part][0]) / 86_400_000
                print(f"step={step:3d}s {part:4s} rows={m.sum():6d} prev={y[m].mean():.1%} precision={p:.0%} {n:4s}: "
                      f"trades={su['trades']:5d} ({su['trades']/ndays:4.1f}/day) avg_net={su.get('avg_ret_bps') or 0:+.2f} bps "
                      f"win={su.get('win_rate') or 0:.1%} net=${su.get('net',0):+.2f}", flush=True)
