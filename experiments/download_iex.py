"""Download one IEX HIST day (free, T+1 pcap.gz; DEEP = price-level book of every symbol on IEX).
Parallel ranged requests into 64 MB chunk files, resumable: rerun to finish missing chunks, then
the chunks are joined into <root>/iex/<date>_<feed>.pcap.gz. Nothing is executed or decompressed.
Usage: python experiments/download_iex.py D:/Ron-Workspace/Research/Trading/downloads 20261030 [DEEP]
"""
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

CHUNK = 64 << 20
WORKERS = 8


def fetch_range(url, a, b, path):
    if os.path.exists(path) and os.path.getsize(path) == b - a + 1:
        return 0
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={'Range': f'bytes={a}-{b}'})
            with urllib.request.urlopen(req, timeout=120) as r, open(path + '.tmp', 'wb') as f:
                while True:
                    buf = r.read(1 << 20)
                    if not buf:
                        break
                    f.write(buf)
            if os.path.getsize(path + '.tmp') == b - a + 1:
                os.replace(path + '.tmp', path)
                return b - a + 1
        except Exception as e:
            print(f'  retry {os.path.basename(path)} ({e})', flush=True)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f'failed {path}')


def main(root, date, feed='DEEP'):
    files = json.load(urllib.request.urlopen(f'https://iextrading.com/api/1.0/hist?date={date}', timeout=60))
    info = next(f for f in files if f['feed'] == feed)
    url, size = info['link'], int(info['size'])
    out_dir = os.path.join(root, 'iex')
    out = os.path.join(out_dir, f"{date}_{info['protocol']}_{feed}{info['version']}.pcap.gz")
    if os.path.exists(out) and os.path.getsize(out) == size:
        print('already done', out)
        return
    part_dir = out + '.parts'
    os.makedirs(part_dir, exist_ok=True)
    ranges = [(a, min(a + CHUNK, size) - 1, os.path.join(part_dir, f'{i:05d}'))
              for i, a in enumerate(range(0, size, CHUNK))]
    print(f'{feed} {date}: {size / 1e9:.2f} GB, {len(ranges)} chunks', flush=True)
    t0, done = time.time(), 0
    with ThreadPoolExecutor(WORKERS) as ex:
        for i, n in enumerate(ex.map(lambda r: fetch_range(url, *r), ranges)):
            done += n
            if i % 10 == 0 or i == len(ranges) - 1:
                el = time.time() - t0
                print(f'  {i + 1}/{len(ranges)} chunks, {done / max(el, 1) / 1e6:.1f} MB/s, {el / 60:.1f} min',
                      flush=True)
    with open(out + '.tmp', 'wb') as f:
        for _, _, p in ranges:
            with open(p, 'rb') as c:
                f.write(c.read())
    assert os.path.getsize(out + '.tmp') == size
    os.replace(out + '.tmp', out)
    for _, _, p in ranges:
        os.remove(p)
    os.rmdir(part_dir)
    print('saved', out, flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
