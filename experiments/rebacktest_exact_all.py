"""Re-backtest every finished hftlab experiment with exit_fill = market (baseline, current code) and exact
(target/stop close at exactly the barrier price). Main model role, val + test partitions.
Writes results/rebacktest_exact_all.csv (one row per experiment x variant x partition)."""
import json
import sys
import time
import traceback
from pathlib import Path

import pandas as pd

from hftlab import config as C
from hftlab.rebacktest import rebacktest_many

OUT = Path("results/rebacktest_exact_all.csv")
VARIANTS = {"market": {"exit_fill": "market"}, "exact": {"exit_fill": "exact"}}

rows, done = [], set()
if OUT.exists():
    prev = pd.read_csv(OUT)
    rows = prev.to_dict("records")
    done = set(prev["experiment_id"])
exps = sorted(d.name for d in C.RUNS_DIR.iterdir()
              if (d / "result.json").exists() and (d / "predictions.parquet").exists())
for i, eid in enumerate(exps, 1):
    if eid in done:
        continue
    t0 = time.time()
    try:
        cfg = json.loads((C.RUNS_DIR / eid / "result.json").read_text())["config"]
        r = rebacktest_many(eid, VARIANTS, log=lambda *a: None)
        t = r["table"]
        for _, x in t.iterrows():
            s = r["variants"][x["variant"]]["results"][x["role"]][x["partition"]]["summary"]
            rows.append({"experiment_id": eid, "name": cfg.get("name"), "instrument": cfg["dataset"].get("instrument"),
                         "side": cfg["label"].get("side"), "split": cfg["split"]["mode"], "model": cfg["model"]["type"],
                         "target_bps": r["variants"][x["variant"]]["backtest"]["target_bps"], **x.to_dict(),
                         "exit_reasons": json.dumps(s.get("exit_reasons", {})), "avg_gross_bps": s.get("avg_gross_bps")})
        print(f"[{i}/{len(exps)}] {eid} ok {time.time() - t0:.0f}s", flush=True)
    except Exception as e:
        rows.append({"experiment_id": eid, "variant": "ERROR", "partition": repr(e)[:300]})
        print(f"[{i}/{len(exps)}] {eid} ERROR {e!r}", flush=True)
        traceback.print_exc(file=sys.stdout)
    pd.DataFrame(rows).to_csv(OUT, index=False)
print("DONE", flush=True)
