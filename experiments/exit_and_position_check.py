"""Is the loss caused by the exit rule or by max_positions=1? Uses a finished experiment's saved scores.
(1) Label view (no execution): outcome mix of ALL signals vs the ones actually traded.
(2) Rebacktest the same signals with different exits / position limits.
Usage: uv run python -m experiments.exit_and_position_check exp_...  """
import sys

import numpy as np
import pandas as pd

from hftlab import config as C
from hftlab import dataset as D
from hftlab.rebacktest import rebacktest_many

eid = sys.argv[1]
r_dir = C.RUNS_DIR / eid
pred = pd.read_parquet(r_dir / "predictions.parquet")
import json
res = json.loads((r_dir / "result.json").read_text())
cfg = C.stored_experiment_config(res["config"])
man = D.load_manifest(res["dataset"]["dataset_id"])
d, H = cfg.label.target_bps, cfg.label.horizon_s

print(f"== {eid}: d={d} H={H} stop={cfg.label.stop_mult}")
print("\n(1) outcome of every signal (score >= threshold), touch-reference, no latency/fees")
for seg in ("dev", "holdout"):
    p = pred[pred.segment == seg].sort_values("t")
    sig = p[p.score_model >= p.threshold_model]
    t = sig.t.to_numpy()
    br = D.bracket_labels(man, t, sig.bid.to_numpy(), sig.ask.to_numpy(), np.ones(len(t), bool), d, H, cfg.label.stop_mult)
    o, g = br["out_fall"], br["gross_fall_bps"]
    tr = pd.read_parquet(r_dir / f"trades_model_{'val' if seg == 'dev' else 'test'}.parquet")
    taken = np.isin(t, tr.signal_t.to_numpy())
    for name, m in (("all signals", np.ones(len(t), bool)), ("traded", taken), ("skipped (position open)", ~taken)):
        oo, gg = o[m], g[m]
        print(f"  {seg:7s} {name:24s} n={m.sum():5d} tp={np.mean(oo == 0):.1%} sl={np.mean(oo == 1):.1%} "
              f"time={np.mean(oo == 2):.1%}  tp/(tp+sl)={np.sum(oo == 0) / max(np.sum(oo < 2), 1):.1%}  gross={np.nanmean(gg):+.2f} bps")
    # without any bracket: just hold for H (pure direction test)
    k = np.searchsorted(t, t)  # noop, keep shape
    print(f"  {seg:7s} signal fwd: mean max drop {sig.fwd_drop_bps.mean():.2f} bps vs max rise {sig.fwd_rise_bps.mean():.2f} bps within H")

print("\n(2) rebacktest same signals (holdout + dev), net & gross bps/trade")
V = {"as run": {}}
for mp in (3, 10):
    V[f"max_positions={mp}"] = {"max_positions": mp}
for sm in (0.5, 1.5, None):
    V[f"stop={sm}x"] = {"stop_mult": sm}
V["no stop, no target (hold H)"] = {"stop_mult": None, "target_bps": 500}
V["target 2x, stop 1x"] = {"target_bps": 2 * d}
V["time exit 60s"] = {"time_exit_s": 60}
out = rebacktest_many(eid, V, roles=["model"], save=False)
tab = out["table"]
cols = [c for c in ("variant", "partition", "trades", "win_rate", "avg_gross_bps", "avg_ret_bps", "net") if c in tab.columns]
with pd.option_context("display.width", 200, "display.max_rows", 100):
    print(tab[cols].to_string(index=False))
