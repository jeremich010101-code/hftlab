"""Spread and trade-price offset on the free Tardis days: used to price fills in the
trades-only Binance backtest. Splits US cash hours (13:30-20:00 UTC) from the rest."""
import glob, os, sys
import numpy as np, pandas as pd
root = sys.argv[1]
for s in ('SPYUSDT', 'QQQUSDT'):
    rows = []
    for f in sorted(glob.glob(os.path.join(root, 'tardis', 'quotes', s, '*.csv.gz'))):
        q = pd.read_csv(f, usecols=['timestamp', 'ask_price', 'bid_price'])
        if q.empty:
            continue
        t = pd.to_datetime(q.timestamp, unit='us')
        mid = (q.ask_price + q.bid_price) / 2
        bps = (q.ask_price - q.bid_price) / mid * 1e4
        dt = t.diff().dt.total_seconds().shift(-1).fillna(0).clip(0, 60)    # time-weight each quote
        us = (t.dt.hour * 60 + t.dt.minute).between(13 * 60 + 30, 20 * 60 - 1)
        w = lambda m: np.average(bps[m], weights=dt[m] + 1e-9)
        tr = pd.read_csv(f.replace('quotes', 'trades'), usecols=['timestamp', 'price'])
        tr['timestamp'] = tr.timestamp.astype('int64')
        qq = pd.DataFrame({'timestamp': q.timestamp.astype('int64'), 'mid': mid})
        m = pd.merge_asof(tr.sort_values('timestamp'), qq.sort_values('timestamp'), on='timestamp')
        half = (np.abs(m.price - m.mid) / m.mid * 1e4).median()
        rows.append({'day': os.path.basename(f)[8:18], 'spread_bps_us': w(us), 'spread_bps_off': w(~us),
                     'trade_vs_mid_bps': half, 'quotes': len(q), 'mid': mid.median()})
    d = pd.DataFrame(rows)
    print(s); print(d.round(3).to_string(index=False))
    print('  median US-hours spread %.2f bps, off-hours %.2f bps\n' % (d.spread_bps_us.median(), d.spread_bps_off.median()))
