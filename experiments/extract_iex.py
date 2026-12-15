"""Extract SPY/QQQ book + trades from one downloaded IEX DEEP day into parquet.
Default (full book): <SYM>_<date>_updates.parquet = every price-level update (rebuild with hft.iex.replay).
--top3: <SYM>_<date>_book3.parquet top-3 snapshots (old format).
Both also write <SYM>_<date>_trades.parquet, in <root>/iex/book/.
Usage: python experiments/extract_iex.py D:/Ron-Workspace/Research/Trading/downloads 20261030 [SPY,QQQ] [--top3]
"""
import glob
import os
import sys
import time

sys.path.insert(0, '.')
from hft.iex import extract, extract_updates


def main(root, date, symbols='SPY,QQQ', top3=False):
    path = glob.glob(os.path.join(root, 'iex', f'{date}_*_DEEP*.pcap.gz'))[0]
    out_dir = os.path.join(root, 'iex', 'book')
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    res = (extract if top3 else extract_updates)(path, symbols.split(','))
    print(f'parsed in {(time.time() - t0) / 60:.1f} min', flush=True)
    for s, (bk, tr) in res.items():
        for name, df in (('book3' if top3 else 'updates', bk), ('trades', tr)):
            f = os.path.join(out_dir, f'{s}_{date}_{name}.parquet')
            df.to_parquet(f)
            print(f'{s} {name}: {len(df):,} rows, {os.path.getsize(f) / 1e6:.1f} MB', flush=True)


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if a != '--top3']
    main(*args, top3='--top3' in sys.argv)
