"""Download Hyperliquid crypto perps from cryptohftdata one UTC day at a time (resumable).

Files: data/cryptohftdata/hl/<SYM>/<type>/<YYYY-MM-DD>.parquet for orderbook, trades, mark_price,
open_interest. Order-book snapshots are thinned to at most one per BOOK_DT_S seconds (older days
have ~0.5 s snapshots, ~40 MB/day for BTC; thinned ~5 MB). Empty days are written as empty files.
  CRYPTOHFTDATA_API_KEY=... uvx --from cryptohftdata python experiments/download_hl_crypto.py \
      2026-04-09 2026-11-04 BTC ETH SOL
"""
import os
import sys
import time

import cryptohftdata as chd
import numpy as np
import pandas as pd

BOOK_DT_S = 5
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'cryptohftdata', 'hl')
TYPES = {'orderbook': chd.get_orderbook, 'trades': chd.get_trades,
         'mark_price': chd.get_mark_price, 'open_interest': chd.get_open_interest}


def thin_book(df):
    """Keep the first full snapshot in each BOOK_DT_S bucket of received_time."""
    if df.empty or 'received_time' not in df:
        return df
    t = np.unique(df['received_time'].to_numpy())
    b = t // int(BOOK_DT_S * 1e9)
    keep = t[np.r_[True, b[1:] != b[:-1]]]
    return df[df['received_time'].isin(keep)]


def main():
    chd.configure_client(api_key=os.environ["CRYPTOHFTDATA_API_KEY"])
    days = pd.date_range(sys.argv[1], sys.argv[2], freq='D').strftime('%Y-%m-%d')
    symbols = sys.argv[3:] or ['BTC', 'ETH', 'SOL']
    for day in days:
        for sym in symbols:
            for kind, fn in TYPES.items():
                path = os.path.join(OUT, sym, kind, f'{day}.parquet')
                if os.path.exists(path):
                    continue
                os.makedirs(os.path.dirname(path), exist_ok=True)
                for attempt in range(3):
                    try:
                        df = fn(symbol=sym, exchange=chd.exchanges.HYPERLIQUID_FUTURES,
                                start_date=day, end_date=day, allow_partial=True)
                        break
                    except Exception as e:                  # network hiccups
                        print(f'{day} {sym} {kind} attempt {attempt + 1} failed: {e}', flush=True)
                        time.sleep(10)
                else:
                    continue
                n_raw = len(df)
                if kind == 'orderbook':
                    df = thin_book(df)
                df.to_parquet(path + '.tmp', index=False)
                os.replace(path + '.tmp', path)
                print(f'{day} {sym} {kind} {n_raw:,} -> {len(df):,}', flush=True)


if __name__ == '__main__':
    main()
