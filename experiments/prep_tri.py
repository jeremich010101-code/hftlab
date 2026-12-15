"""Prepare the hftlab datasets for experiments/tri_label_lgb.py (3-class bracket label, H 900 / 1200 s, look-back 1200 s).

30 s decision grid; feature groups = every group that carried signal in earlier tests + mark (funding / basis) + orderflow
(footprint / volume profile / CVD). `book` and `intensity` are left out: they are snapshot-rate regime flags
(memory snapshot-interval-shift). One process per dataset so the four run in parallel:
    .venv/Scripts/python -u -m experiments.prep_tri BTC      (BTC | ETH | SOL | SP500)
"""
import sys
import time

from hftlab import config as C
from hftlab import dataset as D

GROUPS = ["depth", "returns", "quote_ofi", "deep_book", "trades", "mark", "oi", "time", "orderflow"]
BASE = {"clock": "received", "sampling": "grid", "sample_step_s": 30, "depth_levels": 10, "feature_groups": GROUPS,
        "lookback_s": 1200, "horizons_s": [900, 1200], "seq_resolution_s": 5}
CRYPTO = {"start": "2025-09-29T00:00:00", "end": "2026-11-04T00:00:00"}
DATASETS = {
    "BTC": BASE | CRYPTO | {"instrument": "BTC"},
    "ETH": BASE | CRYPTO | {"instrument": "ETH"},
    "SOL": BASE | CRYPTO | {"instrument": "SOL"},
    "SP500": BASE | {"instrument": "xyz:SP500", "start": "2026-04-09T00:00:00", "end": "2026-11-02T00:00:00"},
}


def cfg(name):
    return C.DatasetConfig(**DATASETS[name])


if __name__ == "__main__":
    for name in sys.argv[1:] or list(DATASETS):
        t0 = time.time()
        man = D.prepare(cfg(name), log=lambda m: print(m, flush=True) if ("WARNING" in m or "dataset" in m or "done" in m) else None,
                        progress=lambda f, m: print(f"  {name} {f:.0%} {m} [{time.time() - t0:.0f}s]", flush=True)
                        if int(f * 100) % 5 == 0 else None)
        print(f"{name}: {len(man['days'])} days ready in {time.time() - t0:.0f}s -> {cfg(name).dataset_id()}", flush=True)
