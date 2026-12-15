"""Find target distance d that gives ~50% positive class on the training (pre-holdout) period.
Usage: uv run python -m experiments.balance_target_scan [dataset_id] [H] [step_s] [end_utc] [side]"""
import sys

import numpy as np
import pandas as pd

from hftlab import dataset as D

ds = sys.argv[1] if len(sys.argv) > 1 else "ds_4dc35b6e0321"
H = int(sys.argv[2]) if len(sys.argv) > 2 else 600
step = int(sys.argv[3]) if len(sys.argv) > 3 else 30
end = pd.Timestamp(sys.argv[4] if len(sys.argv) > 4 else "2026-09-11", tz="UTC").value // 10**6
side = sys.argv[5] if len(sys.argv) > 5 else "fall"
man = D.load_manifest(ds)
base = D.load_dataset(man, 5, H, 600, side=side, kind="touch", decision_step_s=step)
m = base["t"] < end
t, bid, ask = base["t"][m], base["bid"][m], base["ask"][m]
drop = base["fwd_drop_bps" if side == "fall" else "fwd_rise_bps"][m]
print(f"{ds} side={side} H={H}s grid={step}s rows<{sys.argv[4] if len(sys.argv) > 4 else '2026-09-11'}: {len(t):,}")
print("   d | touch prev | bracket tp%   sl%  timeout% | P(tp|resolved)")
rows = []
for d in np.round(np.arange(0.5, 10.01, 0.5), 2):
    touch = (drop > d).mean()
    br = D.bracket_labels(man, t, bid, ask, np.ones(len(t), bool), d, H, 1.0)
    o = br[f"out_{side}"]
    tp, sl, to = (o == 0).mean(), (o == 1).mean(), (o == 2).mean()
    rows.append((d, touch, tp, sl, to))
    print(f"{d:4.1f} | {touch:9.1%} | {tp:10.1%} {sl:6.1%} {to:7.1%}  | {tp / (tp + sl):.1%}")
r = np.array(rows)
qd = np.quantile(drop[np.isfinite(drop)], 0.5)
print(f"\ntouch label: d with exactly 50% positives = median forward move = {qd:.2f} bps")
i = np.argmin(abs(r[:, 2] - 0.5))
print(f"bracket label: closest to 50% is d={r[i, 0]} with {r[i, 2]:.1%} positives (max over grid {r[:, 2].max():.1%})")
