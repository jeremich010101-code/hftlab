"""Degraded oracle: signals = all y=1 rows plus random y=0 rows, so that the signal precision is p.
Same backtest as the run (real latency/fees). Shows the precision needed to break even."""
import sys
sys.path.insert(0, ".")
import numpy as np
from hftlab import rebacktest as RB
from hftlab import backtest as BT
eid = sys.argv[1]
run = RB._Run(eid)
y = run.pred["y"].to_numpy().astype(int)
side = run.signals("model")[1]
c = {"real": RB.resolve_overrides(run.cfg, {})}
thr = {b: 0.5 for b in run.block_end}
rng = np.random.default_rng(0)
for part in ("val", "test"):
    m = run.pname == part
    pos, neg = np.where(m & (y == 1))[0], np.where(m & (y == 0))[0]
    for p in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4):
        k = min(len(neg), int(len(pos) * (1 - p) / p))
        s = (m & (y == 1)).astype(float); s[rng.choice(neg, k, replace=False)] = 1.0
        t = run.backtest(s, side, thr, part, c)["real"]["trades"]
        su = BT.summarize(t, *run.bounds[part])
        print(f"{part} precision={p:.0%}: trades={su['trades']} avg_net={su.get('avg_ret_bps') or 0:+.2f} bps win={su.get('win_rate') or 0:.1%} net=${su.get('net',0):+.2f}")
