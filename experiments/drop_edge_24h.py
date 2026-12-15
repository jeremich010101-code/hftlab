"""Rolling-scheme drop-event counts over ALL trading time: 24 h a day, every calendar day in the
Binance archive (the perps trade 24/7). Same event and costs as drop_edge_rolling.py, both sides:
  fall: a SHORT at Bid1_t wins if min Ask1 over (t, t+H] <= Bid1_t * (1 - cost)
  rise: a LONG  at Ask1_t wins if max Bid1 over (t, t+H] >= Ask1_t * (1 + cost)
A decision every STEP s; both sides are counted at every decision.

The archive days are joined into one continuous per-second series, so windows can cross midnight.
Quotes are trade-based (mid = last trade, bid/ask = mid -/+ half a tick, as hft/binance.py); the
Tardis days show the real spread is ~1 tick in and out of US hours alike. The first 30 min of the
series is the training window. Decisions whose window would run into a missing archive day are
skipped. Each decision is labelled by the session it is opened in:
  us      NYSE trading day, 13:30-20:00 UTC (all data is EDT)
  wk_off  other hours of Mon-Fri (incl. NYSE holidays)
  weekend Sat/Sun (UTC)
Usage: python experiments/drop_edge_24h.py D:/Ron-Workspace/Research/Trading/downloads
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, '.')
from experiments.drop_edge import COSTS, OUT, fwd_min
from hft.binance import NYSE_HOLIDAYS_2026, TICK, US_CLOSE, US_OPEN

TRAIN = 1800
H_MIN = (10, 15, 30, 60)
STEPS = (10, 30, 60, 120, 300, 600)
DAY = 86400


def build(root, symbol):
    """Per-second bid1/ask1, lowest ask and highest bid over all archive days; NaN on missing days."""
    d = os.path.join(root, 'binance', 'aggTrades', symbol)
    files = sorted(os.listdir(d))
    days = pd.date_range(files[0][-14:-4], files[-1][-14:-4])
    have = {f[-14:-4] for f in files}
    last = np.full(len(days) * DAY, np.nan)
    lo = np.full(len(days) * DAY, np.nan)
    hi = np.full(len(days) * DAY, np.nan)
    for i, day in enumerate(days.strftime('%Y-%m-%d')):
        if day not in have:
            continue
        t = pd.read_csv(os.path.join(d, f'{symbol}-aggTrades-{day}.zip'), usecols=['price', 'transact_time'])
        s = (t.transact_time // 1000 - pd.Timestamp(day).value // 10 ** 9).clip(0, DAY - 1) + i * DAY
        a = t.price.groupby(s).agg(['last', 'min', 'max'])
        last[a.index] = a['last'].to_numpy()
        lo[a.index] = a['min'].to_numpy()
        hi[a.index] = a['max'].to_numpy()
    ok = np.repeat([day in have for day in days.strftime('%Y-%m-%d')], DAY)
    mid = pd.Series(last).ffill().bfill().to_numpy()
    prev = np.r_[mid[0], mid[:-1]]
    half = TICK / 2
    lo = np.where(np.isnan(lo), mid, lo)
    hi = np.where(np.isnan(hi), mid, hi)
    bid = np.where(ok, mid - half, np.nan)
    ask = np.where(ok, mid + half, np.nan)
    ask_lo = np.where(ok, np.fmin(prev, lo) + half, np.nan)    # rolling min over a NaN -> NaN
    bid_hi = np.where(ok, np.fmax(prev, hi) - half, np.nan)
    return days, bid, ask, ask_lo, bid_hi


def session(days, sec):
    day = days[sec // DAY]
    tod = sec % DAY
    wd = day.weekday
    us = (wd < 5) & ~day.strftime('%Y-%m-%d').isin(NYSE_HOLIDAYS_2026) & (tod >= US_OPEN) & (tod < US_CLOSE)
    return np.where(us, 'us', np.where(wd < 5, 'wk_off', 'weekend')), day.strftime('%Y-%m-%d')


def main():
    root = sys.argv[1]
    rows = []
    for sym in ('SPYUSDT', 'QQQUSDT'):
        days, bid, ask, ask_lo, bid_hi = build(root, sym)
        print(sym, len(days), 'days,', int(np.isnan(bid).sum() // DAY), 'missing', flush=True)
        for Hm in H_MIN:
            H = Hm * 60
            fm = fwd_min(ask_lo, H)
            fx = -fwd_min(-bid_hi, H)
            for step in STEPS:
                dec = np.arange(TRAIN + step - 1, len(bid) - H, step)
                dec = dec[~np.isnan(bid[dec]) & ~np.isnan(fm[dec])]
                drop = (bid[dec] - fm[dec]) / bid[dec] * 1e4
                rise = (fx[dec] - ask[dec]) / ask[dec] * 1e4
                ses, day = session(days, dec)
                df = pd.DataFrame({'day': day, 'session': ses, 'drop': drop, 'rise': rise})
                for name, c in COSTS.items():
                    df['fall_ev'] = df['drop'] > c
                    df['rise_ev'] = df['rise'] > c
                    for (dd, ss), x in df.groupby(['day', 'session']):
                        rows.append({'sym': sym, 'day': dd, 'session': ss, 'H_min': Hm, 'step_s': step,
                                     'cost': name, 'decisions': len(x), 'falls': int(x.fall_ev.sum()),
                                     'rises': int(x.rise_ev.sum())})
    df = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(f'{OUT}/24h_per_day.csv', index=False)
    # per calendar day = all sessions of that day summed; averages over the days with data
    full = df.groupby(['sym', 'cost', 'H_min', 'step_s', 'day'])[['decisions', 'falls', 'rises']].sum()
    full['session'] = 'all'
    full = full.reset_index()
    both = pd.concat([df, full])
    g = both.groupby(['sym', 'cost', 'session', 'H_min', 'step_s'])
    s = pd.DataFrame({'days': g.day.nunique(), 'decisions/day': g.decisions.mean().round(1),
                      'falls/day': g.falls.mean().round(1), 'falls_median/day': g.falls.median(),
                      'rises/day': g.rises.mean().round(1), 'rises_median/day': g.rises.median(),
                      'decisions_total': g.decisions.sum(), 'falls_total': g.falls.sum(),
                      'rises_total': g.rises.sum()})
    s['fall_%'] = (s.falls_total / s.decisions_total * 100).round(1)
    s['rise_%'] = (s.rises_total / s.decisions_total * 100).round(1)
    s.to_csv(f'{OUT}/24h_summary.csv')
    pd.set_option('display.width', 250)
    for col in ('decisions/day', 'falls/day', 'rises/day', 'fall_%', 'rise_%'):
        print(f'\n=== {col} (columns = rolling step in seconds) ===')
        print(s[col].unstack('step_s').to_string())


if __name__ == '__main__':
    main()
