"""How the legacy touch label's positives split into tp-first / stop-first / timeout under the bracket label.
Usage: uv run python -m experiments.label_bracket_vs_touch [dataset_id] [decision_step_s]"""
import sys

import numpy as np

from hftlab import dataset as D

ds = sys.argv[1] if len(sys.argv) > 1 else "ds_4dc35b6e0321"
step = int(sys.argv[2]) if len(sys.argv) > 2 else 60
man = D.load_manifest(ds)
fee = 2 * 0.9
print(f"dataset {ds}, decisions every {step}s, stop = 1x target, round-trip fees {fee} bps")
for H in (300, 600):
    for d in (10, 15, 20, 25):
        x = D.load_dataset(man, d, H, 60, kind="bracket", stop_mult=1.0, decision_step_s=step)
        for s in ("fall", "rise"):
            o, tch, g = x[f"out_{s}"], x[f"touch_{s}"].astype(bool), x[f"gross_{s}_bps"]
            print(f"H={H:3d} d={d:2d} {s:4s} n={len(o):7,d} touch={tch.mean():6.2%} bracket tp={(o == 0).mean():6.2%} "
                  f"sl={(o == 1).mean():6.2%} | touch=1 rows: tp-first {(o[tch] == 0).mean():5.1%} stop-first {(o[tch] == 1).mean():5.1%} "
                  f"| mean gross all rows {np.nanmean(g):+.2f} bps")
        both_t = (x["touch_fall"] & x["touch_rise"]).astype(bool).mean()
        both_b = ((x["out_fall"] == 0) & (x["out_rise"] == 0)).mean()
        print(f"            both sides 1: touch {both_t:.2%}  bracket {both_b:.2%}")
