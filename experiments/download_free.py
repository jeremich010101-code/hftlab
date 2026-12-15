"""Download free data: Binance public archive (aggTrades + bookDepth, all days) and the free
first-of-month Tardis.dev days (quotes = every best bid/ask change, book_snapshot_25, trades).
Files are stored as downloaded (zip / csv.gz) under the --root directory; nothing is executed."""
import argparse
import os
import re
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

S3 = 'https://s3-ap-northeast-1.amazonaws.com/data.binance.vision?delimiter=/&prefix='
BIN = 'https://data.binance.vision/'
TARDIS = 'https://datasets.tardis.dev/v1/binance-futures/{t}/{y}/{m:02d}/01/{s}.csv.gz'


def list_keys(prefix):
    keys, marker = [], ''
    while True:
        xml = urllib.request.urlopen(S3 + prefix + (f'&marker={marker}' if marker else ''), timeout=60).read().decode()
        page = re.findall(r'<Key>([^<]*\.zip)</Key>', xml)
        keys += page
        if '<IsTruncated>true</IsTruncated>' not in xml or not page:
            return keys
        marker = page[-1]


def fetch(url, path):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return 0
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.part'
    try:
        urllib.request.urlretrieve(url, tmp)
    except urllib.error.HTTPError as e:      # e.g. Tardis month before the symbol was listed
        print('skip', e.code, url, flush=True)
        return 0
    os.replace(tmp, path)
    return os.path.getsize(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--symbols', default='SPYUSDT,QQQUSDT')
    a = ap.parse_args()
    jobs = []
    for s in a.symbols.split(','):
        for t in ('aggTrades', 'bookDepth'):
            for k in list_keys(f'data/futures/um/daily/{t}/{s}/'):
                jobs.append((BIN + k, os.path.join(a.root, 'binance', t, s, os.path.basename(k))))
        for m in range(4, 11):
            for t in ('quotes', 'book_snapshot_25', 'trades'):
                jobs.append((TARDIS.format(t=t, y=2026, m=m, s=s),
                             os.path.join(a.root, 'tardis', t, s, f'{s}_2026-{m:02d}-01.csv.gz')))
    print('files to fetch:', len(jobs), flush=True)
    with ThreadPoolExecutor(8) as ex:
        sizes = list(ex.map(lambda j: fetch(*j), jobs))
    print('downloaded MB: %.1f' % (sum(sizes) / 1e6))


if __name__ == '__main__':
    main()
