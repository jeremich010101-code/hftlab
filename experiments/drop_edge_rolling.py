"""Count of drop events at the rolling scheme's decision points (Plan A / model_fitting.ipynb):
first 30 min of each day = training window, then one decision every STEP s (end of each test
window; the original uses 10 s); each decision opens a SHORT at Bid1, window H, overlapping trades
allowed. Short windows (< 10 min) are left out: too little move to beat the costs.
Event = min Ask1 over (t, t+H] <= Bid1_t * (1 - cost). Costs as in drop_edge.py.
Usage: python experiments/drop_edge_rolling.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, '.')
from experiments.drop_edge import COSTS, OUT, fwd_min

TRAIN = 1800
H_MIN = (10, 15, 30, 60)
STEPS = (10, 30, 60, 120, 300, 600)


def main():
    rows = []
    for sym in ('SPYUSDT', 'QQQUSDT'):
        days = pd.read_pickle(f'results/binance/{sym}_days.pkl')
        for d in sorted(days):
            g = days[d][0]
            bid, ask_lo = g.bid1.to_numpy(), g.min_ask.to_numpy()
            for Hm in H_MIN:
                H = Hm * 60
                fm = fwd_min(ask_lo, H)
                for step in STEPS:
                    dec = np.arange(TRAIN + step - 1, len(g) - H, step)     # decision seconds
                    drop = (bid[dec] - fm[dec]) / bid[dec] * 1e4
                    for name, c in COSTS.items():
                        rows.append({'sym': sym, 'day': d, 'H_min': Hm, 'step_s': step, 'cost': name,
                                     'decisions': len(dec), 'events': int((drop > c).sum())})
    df = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(f'{OUT}/rolling_per_day.csv', index=False)
    g = df.groupby(['sym', 'cost', 'H_min', 'step_s'])
    s = pd.DataFrame({'days': g.day.nunique(), 'decisions_total': g.decisions.sum(),
                      'events_total': g.events.sum(), 'events/day': g.events.mean().round(1),
                      'min/day': g.events.min(), 'median/day': g.events.median(),
                      'max/day': g.events.max(), 'days_with_0': g.events.apply(lambda x: (x == 0).sum())})
    s.to_csv(f'{OUT}/rolling_summary.csv')
    pd.set_option('display.width', 200)
    for col in ('events/day', 'median/day', 'decisions_total', 'events_total'):
        print(f'\n=== {col} (columns = rolling step in seconds) ===')
        print(s[col].unstack('step_s').to_string())


if __name__ == '__main__':
    main()
