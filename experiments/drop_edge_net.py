"""Share and count of windows where a perfect-foresight trade nets MORE than a target profit after
costs (24 h, all archive days, as drop_edge_24h.py). Cost = 8 bps round trip (taker both sides).
  fall: SHORT at Bid1_t, min Ask1 over (t, t+H] <= Bid1_t * (1 - (cost + net)/1e4)
  rise: LONG  at Ask1_t, max Bid1 over (t, t+H] >= Ask1_t * (1 + (cost + net)/1e4)
net = 0 is the break-even count from drop_edge_24h.py; net = 8 needs a 16 bps move.
Usage: python experiments/drop_edge_net.py D:/Ron-Workspace/Research/Trading/downloads
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, '.')
from experiments.drop_edge import OUT, fwd_min
from experiments.drop_edge_24h import H_MIN, TRAIN, build, session

COST = 8.0
NETS = (0, 4, 8, 12, 16)
STEPS = (60, 600)


def main():
    root = sys.argv[1]
    rows = []
    for sym in ('SPYUSDT', 'QQQUSDT'):
        days, bid, ask, ask_lo, bid_hi = build(root, sym)
        for Hm in H_MIN:
            H = Hm * 60
            fm, fx = fwd_min(ask_lo, H), -fwd_min(-bid_hi, H)
            for step in STEPS:
                dec = np.arange(TRAIN + step - 1, len(bid) - H, step)
                dec = dec[~np.isnan(bid[dec]) & ~np.isnan(fm[dec])]
                drop = (bid[dec] - fm[dec]) / bid[dec] * 1e4
                rise = (fx[dec] - ask[dec]) / ask[dec] * 1e4
                ses, day = session(days, dec)
                for net in NETS:
                    f, r = drop > COST + net, rise > COST + net
                    df = pd.DataFrame({'day': day, 'session': ses, 'f': f, 'r': r, 'b': f & r, 'e': f | r})
                    for s in ('all', 'us', 'wk_off', 'weekend'):
                        x = df if s == 'all' else df[df.session == s]
                        n_days = x.day.nunique()
                        rows.append({'sym': sym, 'H_min': Hm, 'step_s': step, 'net_bps': net, 'session': s,
                                     'days': n_days, 'decisions/day': len(x) / n_days,
                                     'fall_%': x.f.mean() * 100, 'rise_%': x.r.mean() * 100,
                                     'both_%': x.b.mean() * 100, 'either_%': x.e.mean() * 100,
                                     'falls/day': x.f.sum() / n_days, 'rises/day': x.r.sum() / n_days,
                                     'either/day': x.e.sum() / n_days})
    d = pd.DataFrame(rows).round(1)
    os.makedirs(OUT, exist_ok=True)
    d.to_csv(f'{OUT}/24h_net_profit.csv', index=False)
    pd.set_option('display.width', 250)
    x = d[d.step_s == 60]
    for col in ('fall_%', 'rise_%', 'either_%'):
        print(f'\n=== {col}, step 60 s (columns = net profit over cost, bps) ===')
        print(x.pivot_table(index=['sym', 'session', 'H_min'], columns='net_bps', values=col).to_string())
    x = d[d.step_s == 600]
    for col in ('falls/day', 'rises/day'):
        print(f'\n=== {col}, step 600 s ===')
        print(x.pivot_table(index=['sym', 'session', 'H_min'], columns='net_bps', values=col).to_string())


if __name__ == '__main__':
    main()
