"""How often does the best ask, within the next H minutes, fall far enough below the current best bid
to pay for a round trip? (Sell at bid1_t, buy back at the lowest ask in (t, t+H].)  Perfect foresight:
this is the size of the opportunity a predictor could catch, not a strategy result.

Costs (Binance TradFi perps, Regular tier): taker 4 bps/side, maker 0. Cost levels tested:
  maker+taker      4 bps  (limit entry at bid, market exit)
  taker+taker      8 bps
  taker+taker+slip 10 bps (adds ~1 bp slippage per side)
The long mirror (best bid rising above current ask) is reported too, for comparison.

Binance days use trade-based quotes from results/binance/*_days.pkl (see hft/binance.py); the free
Tardis days have the real best bid/ask and are used to check that the counts are not an artefact.
Usage: python experiments/drop_edge.py D:/Ron-Workspace/Research/Trading/downloads
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, '.')
from hft.binance import US_OPEN, US_CLOSE

H_MIN = (1, 2, 5, 10, 15, 30, 60)
COSTS = {'maker+taker 4bp': 4.0, 'taker+taker 8bp': 8.0, 'taker+slip 10bp': 10.0}
OUT = 'results/drop_edge'


def fwd_min(x, H):
    """min of x[t+1 .. t+H]; NaN where the window runs past the end of the day."""
    s = pd.Series(x[::-1]).rolling(H, min_periods=H).min().to_numpy()[::-1]
    return np.r_[s[1:], np.nan]


def greedy_trades(bid, ask_lo, H, c):
    """Max number of non-overlapping perfect trades: enter at the first second where the move
    happens, exit at the first second the ask touches the target, then look again."""
    n, t, k = len(bid), 0, 0
    target = bid * (1 - c / 1e4)
    fm = fwd_min(ask_lo, H)
    ev = np.flatnonzero(fm <= target)
    while True:
        i = np.searchsorted(ev, t)
        if i == len(ev):
            return k
        t0 = ev[i]
        hit = t0 + 1 + np.argmax(ask_lo[t0 + 1:t0 + 1 + H] <= target[t0])
        k += 1
        t = hit + 1


def day_stats(bid, ask, ask_lo, bid_hi, mid):
    rows = []
    for Hm in H_MIN:
        H = Hm * 60
        lo = fwd_min(ask_lo, H)
        hi = -fwd_min(-bid_hi, H)
        ok = ~np.isnan(lo)
        drop = (bid[ok] - lo[ok]) / bid[ok] * 1e4       # bps the short could earn before fees
        rise = (hi[ok] - ask[ok]) / ask[ok] * 1e4
        for name, c in COSTS.items():
            ev = drop > c
            rows.append({'H_min': Hm, 'cost': name, 'secs': ok.sum(),
                         'short_frac': ev.mean(), 'long_frac': (rise > c).mean(),
                         'short_runs': int((np.diff(np.r_[0, ev.astype(int)]) == 1).sum()),
                         'short_trades': greedy_trades(bid, ask_lo, H, c),
                         'short_net_bps_when_hit': (drop[ev] - c).mean() if ev.any() else np.nan})
        rows[-1]['med_drop_bps'] = np.median(drop)
    return rows


def binance(symbol):
    days = pd.read_pickle(f'results/binance/{symbol}_days.pkl')
    out = []
    for d in sorted(days):
        g = days[d][0]
        for r in day_stats(g.bid1.to_numpy(), g.ask1.to_numpy(), g.min_ask.to_numpy(),
                           g.max_bid.to_numpy(), g.mid.to_numpy()):
            out.append({'sym': symbol, 'day': d, **r})
    return pd.DataFrame(out)


def tardis(root, symbol):
    """Real best bid/ask, per second over US cash hours: bid/ask = last quote, ask_lo/bid_hi =
    lowest ask / highest bid seen in that second."""
    out = []
    for f in sorted(glob.glob(os.path.join(root, 'tardis', 'quotes', symbol, '*.csv.gz'))):
        day = os.path.basename(f)[-17:-7]
        if pd.Timestamp(day).weekday() >= 5:
            continue
        q = pd.read_csv(f, usecols=['timestamp', 'ask_price', 'bid_price'])
        q['s'] = q.timestamp // 10 ** 6 - pd.Timestamp(day).value // 10 ** 9
        q = q[(q.s >= US_OPEN - 5) & (q.s < US_CLOSE)]
        if q.empty:
            continue
        a = q.groupby('s').agg(bid=('bid_price', 'last'), ask=('ask_price', 'last'),
                               ask_lo=('ask_price', 'min'), bid_hi=('bid_price', 'max'))
        a = a.reindex(np.arange(US_OPEN - 5, US_CLOSE)).ffill()
        lo = np.fmin(a.ask_lo.to_numpy(), a.ask.shift().to_numpy())[5:]   # quote standing from prior sec
        hi = np.fmax(a.bid_hi.to_numpy(), a.bid.shift().to_numpy())[5:]
        a = a.iloc[5:]
        for r in day_stats(a.bid.to_numpy(), a.ask.to_numpy(), lo, hi, None):
            out.append({'sym': symbol, 'day': day, **r})
    return pd.DataFrame(out)


def summarize(df):
    g = df.groupby(['sym', 'cost', 'H_min'])
    s = pd.DataFrame({
        'days': g.day.nunique(),
        'short_%secs': g.short_frac.mean() * 100,
        'long_%secs': g.long_frac.mean() * 100,
        'episodes/day': g.short_runs.mean(),
        'trades/day': g.short_trades.mean(),
        'days_with_0': g.short_trades.apply(lambda x: (x == 0).sum()),
        'net_bps_if_hit': g.short_net_bps_when_hit.mean(),
    })
    return s.round(2)


def main():
    root = sys.argv[1]
    os.makedirs(OUT, exist_ok=True)
    pd.set_option('display.width', 200)
    b = pd.concat([binance(s) for s in ('SPYUSDT', 'QQQUSDT')])
    b.to_csv(f'{OUT}/binance_per_day.csv', index=False)
    t = pd.concat([tardis(root, s) for s in ('SPYUSDT', 'QQQUSDT')])
    t.to_csv(f'{OUT}/tardis_per_day.csv', index=False)
    sb, st = summarize(b), summarize(t)
    sb.to_csv(f'{OUT}/binance_summary.csv')
    st.to_csv(f'{OUT}/tardis_summary.csv')
    print('=== Binance archive, 144 US days each (trade-based quotes) ===')
    print(sb.to_string())
    print('\n=== Tardis real best bid/ask, free weekday days ===')
    print(st.to_string())
    # same days, both sources: is the trade-based count biased?
    m = b.merge(t, on=['sym', 'day', 'H_min', 'cost'], suffixes=('_bin', '_tar'))
    print('\n=== same days, trade-based vs real quotes (short %secs) ===')
    print(m.groupby(['sym', 'cost', 'H_min'])[['short_frac_bin', 'short_frac_tar']].mean().mul(100).round(2).to_string())
    med = b[b.cost == 'taker+slip 10bp'].groupby(['sym', 'H_min']).med_drop_bps.median()
    print('\nmedian (bid_t - min future ask) in bps:'); print(med.round(2).to_string())


if __name__ == '__main__':
    main()
