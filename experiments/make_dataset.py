"""Labelled dataset: QQQUSDT, decisions opened in US cash hours (13:30-20:00 UTC, NYSE days),
60 min window, one row per minute.

Row t = decision at the end of second t (13:30:59, 13:31:59, ..., 19:59:59 UTC).
Features (hft/binance.features): trades and 30 s bookDepth up to the end of second t only.
A one-hour warm-up before 13:30 is loaded so the long look-backs are real at the open, and one
hour after 20:00 so the last windows are complete (the perp trades 24/7).

Labels, window (t, t+60 min], taker both sides = 8 bps round trip:
  drop_bps   = (Bid1_t - min Ask1) / Bid1_t      best short exit, before fees
  rise_bps   = (max Bid1 - Ask1_t) / Ask1_t      best long exit, before fees
  y_fall     = drop_bps > 16   (short nets > 8 bps after the 8 bps cost)
  y_rise     = rise_bps > 16   (long nets > 8 bps)
  short_exit_bps / long_exit_bps = gross result of a time exit at t+60 min (market, crosses spread)
Quotes are trade-based (mid = last trade, bid/ask = mid -/+ half a tick); the Tardis days show the
real spread is ~1 tick.

Labels of rows less than 60 min apart overlap: split train/test by day. To subsample to a longer
step (e.g. 10 min) use `minute_of_session % 10 == 9`.
Usage: python experiments/make_dataset.py D:/Ron-Workspace/Research/Trading/downloads
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, '.')
from experiments.drop_edge import fwd_min
from hft.binance import US_CLOSE, US_OPEN, build_day, features, trading_days

SYMBOL = 'QQQUSDT'
H = 3600
STEP = 60
COST, NET = 8.0, 8.0
PAD = 3600
OUT = 'results/datasets'


def day_rows(root, day):
    g = build_day(root, SYMBOL, day, start=US_OPEN - PAD, end=US_CLOSE + PAD)
    f = features(g)
    bid, ask = g.bid1.to_numpy(), g.ask1.to_numpy()
    lo, hi = fwd_min(g.min_ask.to_numpy(), H), -fwd_min(-g.max_bid.to_numpy(), H)
    t = np.arange(PAD + STEP - 1, PAD + (US_CLOSE - US_OPEN), STEP)     # decisions inside US hours
    d = pd.DataFrame({'day': day, 'sec': g.sec.to_numpy()[t],
                      'minute_of_session': (t - PAD) // 60, 'mid': g.mid.to_numpy()[t]})
    d['time_utc'] = pd.Timestamp(day) + pd.to_timedelta(d.sec + 1, unit='s')
    d = pd.concat([d, f.iloc[t].reset_index(drop=True)], axis=1)
    d['drop_bps'] = (bid[t] - lo[t]) / bid[t] * 1e4
    d['rise_bps'] = (hi[t] - ask[t]) / ask[t] * 1e4
    d['short_exit_bps'] = (bid[t] - ask[t + H]) / bid[t] * 1e4
    d['long_exit_bps'] = (bid[t + H] - ask[t]) / ask[t] * 1e4
    d['y_fall'] = (d.drop_bps > COST + NET).astype(int)
    d['y_rise'] = (d.rise_bps > COST + NET).astype(int)
    return d


def main():
    root = sys.argv[1]
    days = trading_days(root, SYMBOL)
    df = pd.concat([day_rows(root, d) for d in days], ignore_index=True)
    assert df[['drop_bps', 'rise_bps', 'short_exit_bps', 'long_exit_bps']].notna().all().all()
    os.makedirs(OUT, exist_ok=True)
    path = f'{OUT}/{SYMBOL}_us_H60_net8.parquet'
    df.to_parquet(path, index=False)
    print(path, df.shape, f'{df.day.nunique()} days {df.day.min()}..{df.day.max()}')
    print('y_fall %.1f%%  y_rise %.1f%%  both %.1f%%  neither %.1f%%' % (
        df.y_fall.mean() * 100, df.y_rise.mean() * 100, (df.y_fall & df.y_rise).mean() * 100,
        (~df.y_fall.astype(bool) & ~df.y_rise.astype(bool)).mean() * 100))
    m = df.groupby('day')[['y_fall', 'y_rise']].mean() * 100
    print('per-day positive %%: fall median %.1f (min %.1f, max %.1f), rise median %.1f (min %.1f, max %.1f)' % (
        m.y_fall.median(), m.y_fall.min(), m.y_fall.max(), m.y_rise.median(), m.y_rise.min(), m.y_rise.max()))


if __name__ == '__main__':
    main()
