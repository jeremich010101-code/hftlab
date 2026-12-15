"""Perfect / degraded-precision oracle with concurrent positions (max_positions), at given decision steps.
Usage: oracle_positions.py exp_id step_s [step_s ...]"""
import sys
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from hftlab import rebacktest as RB, backtest as BT, dataset as D

eid, steps = sys.argv[1], [int(s) for s in sys.argv[2:]]
run = RB._Run(eid); cfg = run.cfg; wins = run.result["rolling"]["windows"]
POS = (1, 3, 10, 50)
c = {f"pos{p}": RB.resolve_overrides(cfg, {"max_positions": p}) for p in POS}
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
    for part in ("test",):
        m = run.pname == part
        pos, neg = np.where(m & (y == 1))[0], np.where(m & (y == 0))[0]
        ndays = (run.bounds[part][1] - run.bounds[part][0]) / 86_400_000
        for p in (1.0, 0.7, 0.6, 0.5):
            s = (m & (y == 1)).astype(float)
            kk = min(len(neg), int(len(pos) * (1 - p) / p)); s[rng.choice(neg, kk, replace=False)] = 1.0
            rr = run.backtest(s, side, thr, part, c)
            for n, r in rr.items():
                tr = r["trades"]; su = BT.summarize(tr, *run.bounds[part])
                # peak concurrent exposure
                conc = 0
                if len(tr):
                    ev = np.r_[tr["entry_t"].to_numpy(), tr["exit_t"].to_numpy()] if "entry_t" in tr else None
                    if ev is not None:
                        sg = np.r_[np.ones(len(tr)), -np.ones(len(tr))]; o = np.lexsort((sg, ev)); conc = int(np.cumsum(sg[o]).max())
                print(f"step={step:2d}s {part} precision={p:.0%} {n:5s}: signals={int(s[m].sum()):6d} trades={su['trades']:6d} "
                      f"({su['trades']/ndays:5.1f}/day) peak_open={conc:2d} avg_net={su.get('avg_ret_bps') or 0:+.2f} bps "
                      f"win={su.get('win_rate') or 0:.1%} net=${su.get('net',0):+9.2f} maxDD=${su.get('max_drawdown') or 0:.2f}", flush=True)
