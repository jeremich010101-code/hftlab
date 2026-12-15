"""IEX HIST DEEP (pcapng.gz, IEX-TP v1, DEEP v1.0) -> per-symbol top-N book and trades.

DEEP sends price-level updates (aggregated size at a price, 0 = level removed) for every symbol on
IEX. Bit 0x01 of the flags marks the end of an atomic event: the book is only consistent there, so
a snapshot is taken only on those messages, and only when the top N levels changed.
Only IEX's own book: the IEX best bid/ask is not always the national best (NBBO).

Message layouts used (little endian, prices x 1e4, timestamps ns since epoch):
  '8' / '5'  price level update buy / sell: type flags ts(8) symbol(8) size(4) price(8)
  'T'        trade report:                   type flags ts(8) symbol(8) size(4) price(8) id(8)
"""
import gzip
import struct
from array import array

import numpy as np
import pandas as pd

UPD = struct.Struct('<BBq8sIq')
TRD = struct.Struct('<BBq8sIqq')


def _packets(path):
    """Yield UDP payloads from a gzipped pcapng (also merged files with several sections)."""
    with gzip.open(path, 'rb') as f:
        buf, p = b'', 0
        while True:
            if len(buf) - p < 1 << 20:
                more = f.read(64 << 20)
                buf = buf[p:] + more
                p = 0
                if not more and len(buf) < 12:
                    return
            bt, bl = struct.unpack_from('<II', buf, p)
            if bl == 0 or p + bl > len(buf):
                if not more:
                    return
                continue
            if bt == 6:                                     # enhanced packet block
                cap = struct.unpack_from('<I', buf, p + 20)[0]
                q = p + 28 + 14                             # Ethernet header
                q += (buf[q] & 0x0F) * 4 + 8                # IPv4 header + UDP header
                yield buf[q:p + 28 + cap]
            p += bl


def extract(path, symbols=('SPY', 'QQQ'), levels=3):
    """Return {symbol: (book DataFrame, trades DataFrame)}."""
    keys = {s.encode().ljust(8): s for s in symbols}
    books = {s: ({}, {}) for s in symbols}                  # bids, asks: price -> size
    snaps = {s: [] for s in symbols}
    trades = {s: [] for s in symbols}
    last = {s: None for s in symbols}
    for d in _packets(path):
        if not any(k in d for k in keys):                   # most packets are other symbols
            continue
        cnt = struct.unpack_from('<H', d, 14)[0]
        m = 40
        for _ in range(cnt):
            L = struct.unpack_from('<H', d, m)[0]
            t = d[m + 2]
            if t in (0x38, 0x35):
                _, flags, ts, sym, size, px = UPD.unpack_from(d, m + 2)
                s = keys.get(sym)
                if s is not None:
                    side = books[s][0 if t == 0x38 else 1]
                    if size:
                        side[px] = size
                    else:
                        side.pop(px, None)
                    if flags & 1:
                        b = sorted(books[s][0].items(), reverse=True)[:levels]
                        a = sorted(books[s][1].items())[:levels]
                        top = tuple(b), tuple(a)
                        if top != last[s]:
                            last[s] = top
                            row = [ts]
                            for i in range(levels):
                                bp, bq = b[i] if i < len(b) else (0, 0)
                                ap, aq = a[i] if i < len(a) else (0, 0)
                                row += [bp, bq, ap, aq]
                            snaps[s].append(row)
            elif t == 0x54:
                _, _, ts, sym, size, px, _ = TRD.unpack_from(d, m + 2)
                s = keys.get(sym)
                if s is not None:
                    trades[s].append((ts, px, size))
            m += 2 + L
    return _frames(symbols, snaps, trades, levels)


def extract_updates(path, symbols=('SPY', 'QQQ')):
    """Full book as raw updates: {symbol: (updates DataFrame, trades DataFrame)}.
    updates: ts, side (1 bid / -1 ask), price, size (0 = level removed), end (1 = end of atomic event).
    Rebuild the book at any time with replay()."""
    keys = {s.encode().ljust(8): s for s in symbols}
    ups = {s: [array('q') for _ in range(5)] for s in symbols}     # ts, side, price, size, end
    trades = {s: [] for s in symbols}
    for d in _packets(path):
        if not any(k in d for k in keys):
            continue
        cnt = struct.unpack_from('<H', d, 14)[0]
        m = 40
        for _ in range(cnt):
            L = struct.unpack_from('<H', d, m)[0]
            t = d[m + 2]
            if t in (0x38, 0x35):
                _, flags, ts, sym, size, px = UPD.unpack_from(d, m + 2)
                s = keys.get(sym)
                if s is not None:
                    for col, v in zip(ups[s], (ts, 1 if t == 0x38 else -1, px, size, flags & 1)):
                        col.append(v)
            elif t == 0x54:
                _, _, ts, sym, size, px, _ = TRD.unpack_from(d, m + 2)
                s = keys.get(sym)
                if s is not None:
                    trades[s].append((ts, px, size))
            m += 2 + L
    out = {}
    for s in symbols:
        a = [np.frombuffer(c, dtype=np.int64) for c in ups[s]]
        up = pd.DataFrame({'ts': pd.to_datetime(a[0], unit='ns'), 'side': a[1].astype(np.int8),
                           'price': a[2] / 1e4, 'size': a[3], 'end': a[4].astype(np.int8)})
        tr = pd.DataFrame(np.array(trades[s], dtype=np.int64).reshape(-1, 3), columns=['ts', 'price', 'size'])
        tr['price'] = tr['price'] / 1e4
        tr['ts'] = pd.to_datetime(tr['ts'], unit='ns')
        out[s] = up, tr
    return out


def replay(updates, times):
    """Full book at each sample time (state after the last complete event at or before it).
    Returns long DataFrame: time, side (1 bid / -1 ask), level (1 = best), price, size."""
    ts = updates['ts'].values.astype(np.int64)
    side, px, sz, end = (updates[c].values for c in ('side', 'price', 'size', 'end'))
    times = np.sort(pd.to_datetime(times).values.astype(np.int64))
    book = {1: {}, -1: {}}
    rows, j, n = [], 0, len(ts)

    def snap(t):
        for sd, rev in ((1, True), (-1, False)):
            for lv, (p, q) in enumerate(sorted(book[sd].items(), reverse=rev), 1):
                rows.append((t, sd, lv, p, q))

    while j < len(times) and n and times[j] < ts[0]:
        snap(times[j])
        j += 1
    for i in range(n):
        if j == len(times):
            break
        b = book[side[i]]
        if sz[i]:
            b[px[i]] = sz[i]
        else:
            b.pop(px[i], None)
        if end[i]:                                          # book consistent only at event ends
            nxt = ts[i + 1] if i + 1 < n else np.iinfo(np.int64).max
            while j < len(times) and times[j] < nxt:
                snap(times[j])
                j += 1
    df = pd.DataFrame(rows, columns=['time', 'side', 'level', 'price', 'size'])
    df['time'] = pd.to_datetime(df['time'])
    return df


def _frames(symbols, snaps, trades, levels):
    cols = ['ts'] + [f'{c}{i}' for i in range(1, levels + 1) for c in ('bid', 'bid_qty', 'ask', 'ask_qty')]
    out = {}
    for s in symbols:
        bk = pd.DataFrame(np.array(snaps[s], dtype=np.int64).reshape(-1, len(cols)), columns=cols)
        tr = pd.DataFrame(np.array(trades[s], dtype=np.int64).reshape(-1, 3), columns=['ts', 'price', 'size'])
        for df, pcols in ((bk, [c for c in cols if c[:3] in ('bid', 'ask') and 'qty' not in c]), (tr, ['price'])):
            df[pcols] = df[pcols] / 1e4
            df['ts'] = pd.to_datetime(df['ts'], unit='ns')
        out[s] = bk, tr
    return out
