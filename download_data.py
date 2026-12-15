import os
from pathlib import Path

import cryptohftdata as chd
import pandas as pd

SYMBOL = "XYZ:SP500"
START_DATE = "2026-10-03"
END_DATE = "2026-11-03"

out_dir = Path(__file__).parent / "data" / "cryptohftdata"
out_dir.mkdir(parents=True, exist_ok=True)
out_path = out_dir / f"open_interest_{SYMBOL.replace(':', '_')}_{START_DATE}_{END_DATE}.parquet"

if out_path.exists():
    print(f"Already downloaded, loading {out_path}")
    open_interest = pd.read_parquet(out_path)
else:
    chd.configure_client(api_key=os.environ["CRYPTOHFTDATA_API_KEY"])
    open_interest = chd.get_open_interest(
        symbol=SYMBOL,
        exchange=chd.exchanges.HYPERLIQUID_FUTURES,
        start_date=START_DATE,
        end_date=END_DATE,
    )
    open_interest.to_parquet(out_path, index=False)
    print(f"Saved to {out_path}")

print(f"{len(open_interest):,} rows")
print(open_interest.head())
