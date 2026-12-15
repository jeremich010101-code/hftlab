"""Perfect-signal upper bound: replace the model score with the true label y (oracle) in a finished hftlab
run's saved predictions and push it through the SAME backtest (latency, taker depth fills, fees).
Usage: .venv/Scripts/python experiments/oracle_signals.py exp_id [exp_id ...]"""
import sys
sys.path.insert(0, ".")
import numpy as np
from hftlab import rebacktest as RB
from hftlab import backtest as BT

VARIANTS = {
    "real (lat500, fee0.9)": {},
    "fee0.45": {"fees": {"taker_bps": 0.45}},
    "fee0": {"fees": {"taker_bps": 0.0}},
    "lat0, fee0.9": {"latency_entry_ms": 0, "latency_exit_ms": 0},
    "lat0, fee0": {"latency_entry_ms": 0, "latency_exit_ms": 0, "fees": {"taker_bps": 0.0}},
}

for eid in sys.argv[1:]:
    run = RB._Run(eid)
    y = run.pred["y"].to_numpy().astype(float)
    lab = run.cfg.label
    print(f"\n=== {eid}: label {lab.kind} side={lab.side} d={lab.target_bps} H={lab.horizon_s}s stop={lab.stop_mult}x ===")
    side = run.signals("model")[1]
    resolved = {n: RB.resolve_overrides(run.cfg, ov) for n, ov in VARIANTS.items()}
    thr = {b: 0.5 for b in run.block_end}            # trade exactly the rows with y == 1
    for part in ("val", "test"):
        m = run.pname == part
        print(f"[{part}] rows={m.sum()} y=1 rows={int(y[m].sum())} ({y[m].mean():.2%})")
        rr = run.backtest(y, side, thr, part, resolved)
        for n, r in rr.items():
            t = r["trades"]
            s = BT.summarize(t, *run.bounds[part])
            extra = ""
            if len(t) and "exit_reason" in t.columns:
                extra = " exits=" + str(t["exit_reason"].value_counts().to_dict())
            print(f"  {n:24s} trades={s['trades']:5d} avg_net={s.get('avg_ret_bps') or 0:+.2f} bps "
                  f"win={s.get('win_rate') or 0:.1%} gross=${s.get('gross',0):+.2f} fees=${s.get('fees',0):.2f} "
                  f"net=${s.get('net',0):+.2f}{extra}")
