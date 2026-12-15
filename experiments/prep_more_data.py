"""Prepare the hftlab datasets for experiments/more_data_test.py (same settings as the reference runs, longer periods).
One process per dataset so the four preparations run in parallel:  python -m experiments.prep_more_data <name>"""
import json
import sys
import time

from hftlab import config as C
from hftlab import dataset as D

REF = json.loads((C.RUNS_DIR / "exp_20261109_131648_32e788" / "config.json").read_text())["dataset"]
SP_REF = json.loads((C.RUNS_DIR / "exp_20261109_103822_826d50" / "config.json").read_text())["dataset"]
CRYPTO_END = "2026-11-04T00:00:00"
DATASETS = {
    "SOL_long": REF | {"instrument": "SOL", "start": "2025-09-29T00:00:00", "end": CRYPTO_END},
    "BTC_long": REF | {"instrument": "BTC", "start": "2025-09-29T00:00:00", "end": CRYPTO_END},
    "ETH_long": REF | {"instrument": "ETH", "start": "2025-09-29T00:00:00", "end": CRYPTO_END},
    "SP500_long": SP_REF | {"start": "2026-04-09T00:00:00", "end": "2026-11-02T00:00:00"},
}


def cfg(name):
    return C.DatasetConfig(**DATASETS[name])


if __name__ == "__main__":
    for name in sys.argv[1:] or list(DATASETS):
        t0 = time.time()
        man = D.prepare(cfg(name), log=lambda m: print(m, flush=True) if ("WARNING" in m or "dataset" in m) else None,
                        progress=lambda f, m: print(f"  {name} {f:.0%} {m}", flush=True) if int(f * 100) % 10 == 0 and "built" in m else None)
        print(f"{name}: {len(man['days'])} days ready in {time.time() - t0:.0f}s -> {cfg(name).dataset_id()}", flush=True)
