"""Test fixtures. Tests never touch the real lab/ directory: HFTLAB_WORK_DIR points at a temp dir,
and integration tests use a clearly labelled SYNTHETIC raw dataset written to a temp raw dir."""
import os
import sys
import tempfile
from pathlib import Path

_TMP = Path(tempfile.mkdtemp(prefix="hftlab_test_"))
os.environ["HFTLAB_WORK_DIR"] = str(_TMP / "lab")
os.environ["HFTLAB_RAW_DIR"] = str(_TMP / "raw")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import pytest  # noqa: E402

from hftlab import config as C  # noqa: E402

SYN_DAYS = ["2030-01-01", "2030-01-02", "2030-01-03", "2030-01-04", "2030-01-05", "2030-01-06"]


def write_synthetic_raw(raw: Path, days=SYN_DAYS, step_ms=2000, seed=0, gap=None):
    """SYNTHETIC test data in the cryptohftdata raw layout (20-level snapshots, trades, mark).
    Random-walk mid with occasional sharp drops so both label classes occur. `gap` = (start_ms, end_ms) to omit."""
    rng = np.random.default_rng(seed)
    for k in ("orderbook", "trades", "mark_price", "open_interest"):
        (raw / k).mkdir(parents=True, exist_ok=True)
    mid = 5000.0
    for day in days:
        t0 = int(np.datetime64(day, "ms").astype(np.int64))
        ts = np.arange(t0, t0 + 86_400_000, step_ms)
        if gap:
            ts = ts[(ts < gap[0]) | (ts >= gap[1])]
        steps = rng.normal(0, 0.15, len(ts)) + np.where(rng.random(len(ts)) < 0.002, -4.0, 0) + np.where(rng.random(len(ts)) < 0.002, 4.0, 0)
        mids = mid + np.cumsum(steps)
        mid = float(mids[-1])
        rows = {k: [] for k in ("received_time", "event_time", "transaction_time", "symbol", "event_type", "first_update_id",
                                "final_update_id", "prev_final_update_id", "last_update_id", "side", "price", "quantity", "order_count")}
        for t, m in zip(ts, mids):
            bb = np.round(m - 0.05, 1)
            for side, sgn, best in (("bid", -1, bb), ("ask", 1, bb + 0.1)):
                for lv in range(20):
                    rows["received_time"].append(int(t) * 1_000_000 + 300_000_000)
                    rows["event_time"].append(int(t))
                    rows["transaction_time"].append(int(t))
                    rows["symbol"].append("xyz:SP500")
                    rows["event_type"].append("snapshot")
                    rows["first_update_id"].append(None)
                    rows["final_update_id"].append(int(t))
                    rows["prev_final_update_id"].append(None)
                    rows["last_update_id"].append(int(t))
                    rows["side"].append(side)
                    rows["price"].append(f"{best + sgn * 0.1 * lv:.1f}")
                    rows["quantity"].append(f"{rng.uniform(0.5, 20):.3f}")
                    rows["order_count"].append(int(rng.integers(1, 6)))
        pl.DataFrame(rows).write_parquet(raw / "orderbook" / f"{day}.parquet")
        n = len(ts) // 3
        ti = rng.choice(len(ts), n, replace=False)
        pl.DataFrame({"received_time": ts[ti] * 1_000_000 + 200_000_000, "event_time": ts[ti], "symbol": ["xyz:SP500"] * n,
                      "trade_id": rng.integers(0, 2**60, n), "price": [f"{v:.1f}" for v in mids[ti]],
                      "quantity": [f"{v:.3f}" for v in rng.uniform(0.01, 2, n)], "trade_time": ts[ti],
                      "is_buyer_maker": rng.random(n) < 0.5, "order_type": ["market"] * n}).write_parquet(raw / "trades" / f"{day}.parquet")
        mk = ts[::8]
        pl.DataFrame({"received_time": mk * 1_000_000, "event_time": mk * 1_000_000, "symbol": ["xyz:SP500"] * len(mk),
                      "mark_price": [f"{v:.1f}" for v in mids[::8]], "index_price": [f"{v + 1:.1f}" for v in mids[::8]],
                      "estimated_settle_price": [None] * len(mk), "funding_rate": ["0.00001"] * len(mk),
                      "next_funding_time": [None] * len(mk)}).write_parquet(raw / "mark_price" / f"{day}.parquet")
        oi = 50000 + np.cumsum(rng.normal(0, 5, len(mk)))
        perm = rng.permutation(len(mk))          # real files are not guaranteed sorted
        pl.DataFrame({"received_time": (mk * 1_000_000)[perm], "symbol": ["xyz:SP500"] * len(mk),
                      "sum_open_interest": [f"{v:.3f}" for v in oi[perm]], "sum_open_interest_value": [None] * len(mk),
                      "timestamp": (mk * 1_000_000)[perm]}).write_parquet(raw / "open_interest" / f"{day}.parquet")


@pytest.fixture(scope="session")
def synthetic_raw():
    raw = Path(os.environ["HFTLAB_RAW_DIR"])
    if not (raw / "orderbook").exists():
        write_synthetic_raw(raw)
    return raw
