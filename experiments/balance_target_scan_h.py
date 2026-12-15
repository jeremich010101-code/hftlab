"""Class balance vs target distance for horizons beyond the cached 600 s (touch = target hit, stop ignored).
Validity uses the cached 600 s mask (gaps between 600 s and H are not checked).
Usage: uv run python -m experiments.balance_target_scan_h [dataset_id] [step_s] [end_utc] [side]"""
import sys

import numpy as np
import pandas as pd

from hftlab import dataset as D

ds = sys.argv[1] if len(sys.argv) > 1 else "ds_4dc35b6e0321"
step = int(sys.argv[2]) if len(sys.argv) > 2 else 30
end = pd.Timestamp(sys.argv[3] if len(sys.argv) > 3 else "2026-09-11", tz="UTC").value // 10**6
side = sys.argv[4] if len(sys.argv) > 4 else "fall"
man = D.load_manifest(ds)
base = D.load_dataset(man, 5, 600, 600, side=side, kind="touch", decision_step_s=step)
for H in (600, 900, 1200):
    m = base["t"] + H * 1000 <= end
    t, bid, ask = base["t"][m], base["bid"][m], base["ask"][m]
    v = np.ones(len(t), bool)
    print(f"\nside={side} H={H}s grid={step}s rows: {len(t):,}")
    print("   d | touch prev | bracket tp%   sl%  timeout% | P(tp|resolved)")
    best = []
    for d in (0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10):
        to = D.bracket_labels(man, t, bid, ask, v, d, H, None)[f"out_{side}"]
        o = D.bracket_labels(man, t, bid, ask, v, d, H, 1.0)[f"out_{side}"]
        tp, sl = (o == 0).mean(), (o == 1).mean()
        touch = (to == 0).mean()
        best.append((d, touch, tp))
        print(f"{d:4.1f} | {touch:9.1%} | {tp:10.1%} {sl:6.1%} {(o == 2).mean():7.1%}  | {tp / (tp + sl):.1%}")
    b = np.array(best)
    # interpolate touch 50% crossing (touch prevalence decreasing in d)
    dd = np.interp(0.5, b[::-1, 1], b[::-1, 0])
    i = b[:, 2].argmax()
    print(f"H={H}: touch 50% at d~{dd:.2f} bps; bracket max {b[i, 2]:.1%} at d={b[i, 0]}")
