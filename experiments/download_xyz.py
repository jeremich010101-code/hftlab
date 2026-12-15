"""Download Hyperliquid xyz perps from cryptohftdata one UTC day at a time (resumable).

Files: xyz:SP500 -> data/cryptohftdata/daily/<type>/<YYYY-MM-DD>.parquet (legacy layout);
other symbols -> data/cryptohftdata/xyz/<NAME>/<type>/<YYYY-MM-DD>.parquet. Types: orderbook,
trades, mark_price, open_interest. Books are kept unthinned. Days with no data are written as
empty files so a rerun skips them. The package is not installed in the conda env; run it via uv:
  CRYPTOHFTDATA_API_KEY=... uvx --from cryptohftdata python experiments/download_xyz.py 2026-04-01 2026-11-02 [NATGAS]
"""
import os
import sys
import time

import cryptohftdata as chd
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'cryptohftdata')
TYPES = {'orderbook': chd.get_orderbook, 'trades': chd.get_trades,
         'mark_price': chd.get_mark_price, 'open_interest': chd.get_open_interest}


def main():
    chd.configure_client(api_key=os.environ['CRYPTOHFTDATA_API_KEY'])
    days = pd.date_range(sys.argv[1], sys.argv[2], freq='D').strftime('%Y-%m-%d')
    name = (sys.argv[3] if len(sys.argv) > 3 else 'SP500').upper()
    symbol = f'XYZ:{name}'
    out = os.path.join(ROOT, 'daily') if name == 'SP500' else os.path.join(ROOT, 'xyz', name)
    for day in days:
        for kind, fn in TYPES.items():
            path = os.path.join(out, kind, f'{day}.parquet')
            if os.path.exists(path):
                continue
            os.makedirs(os.path.dirname(path), exist_ok=True)
            for attempt in range(3):
                try:
                    df = fn(symbol=symbol, exchange=chd.exchanges.HYPERLIQUID_FUTURES,
                            start_date=day, end_date=day, allow_partial=True)
                    break
                except Exception as e:                      # network hiccups
                    print(f'{day} {kind} attempt {attempt + 1} failed: {e}', flush=True)
                    time.sleep(10)
            else:
                continue
            df.to_parquet(path + '.tmp', index=False)
            os.replace(path + '.tmp', path)
            print(f'{day} {name} {kind} {len(df):,}', flush=True)


if __name__ == '__main__':
    main()
