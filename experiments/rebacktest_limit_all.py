"""Re-backtest every finished hftlab experiment (saved predictions, no retraining) with three exit models:
  market       = as run: target/stop/time exits are taker market orders after latency (taker fee on both legs)
  limit_taker  = take-profit rests as a limit at the target price (fill when traded through), taker fee kept
                 -> isolates the fill-price effect of the limit order
  limit        = same, maker fee on the take-profit leg (instrument default: crypto 1.5 bps, xyz:SP500 0.3 bps)
Stops and time exits are taker market orders in all three. Main model role, val + test partitions.
Writes results/rebacktest_limit_all.csv (one row per experiment x variant x partition); resumable."""
import json
import sys
import time
import traceback
from pathlib import Path

import pandas as pd

from hftlab import config as C
from hftlab.rebacktest import rebacktest_many

OUT = Path("results/rebacktest_limit_all.csv")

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
        inst = cfg["dataset"].get("instrument") or C.DEFAULT_INSTRUMENT
        taker = C.stored_experiment_config(cfg).backtest.fees.taker_bps
        maker = float(C.INSTRUMENTS[inst]["maker_fee_bps"])
        variants = {"market": {"exit_fill": "market", "fees": {"maker_bps": taker}},
                    "limit_taker": {"exit_fill": "limit", "fees": {"maker_bps": taker}},
                    "limit": {"exit_fill": "limit", "fees": {"maker_bps": maker}}}
        r = rebacktest_many(eid, variants, log=lambda *a: None)
        for _, x in r["table"].iterrows():
            s = r["variants"][x["variant"]]["results"][x["role"]][x["partition"]]["summary"]
            rows.append({"experiment_id": eid, "name": cfg.get("name"), "instrument": inst,
                         "side": cfg["label"].get("side"), "split": cfg["split"]["mode"], "model": cfg["model"]["type"],
                         "target_bps": r["variants"][x["variant"]]["backtest"]["target_bps"], "taker_bps": taker,
                         "maker_bps": r["variants"][x["variant"]]["backtest"]["fees"]["maker_bps"], **x.to_dict(),
                         "exit_reasons": json.dumps(s.get("exit_reasons", {})), "maker_exits": s.get("maker_exits"),
                         "avg_gross_bps": s.get("avg_gross_bps"), "turnover": s.get("turnover")})
        print(f"[{i}/{len(exps)}] {eid} ok {time.time() - t0:.0f}s", flush=True)
    except Exception as e:
        rows.append({"experiment_id": eid, "variant": "ERROR", "partition": repr(e)[:300]})
        print(f"[{i}/{len(exps)}] {eid} ERROR {e!r}", flush=True)
        traceback.print_exc(file=sys.stdout)
    pd.DataFrame(rows).to_csv(OUT, index=False)
print("DONE", flush=True)
