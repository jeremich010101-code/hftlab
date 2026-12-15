"""Dev-only diagnostic: the run_exits.py grid with no stop-loss (take-profit or time exit only).
Uses the cached OOS probabilities; never touches hold-out."""
import itertools
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_binance as rb
from run_exits import THETAS, HORIZONS, T_MULT, QS, oos_probs, run_rule, score

rows = []
for s in ('SPYUSDT', 'QQQUSDT'):
    days = rb.load(s, 'results/binance')
    for theta, H, side in itertools.product(THETAS, HORIZONS, (-1, 1)):
        probs = oos_probs(s, days, theta, H, side, 'results/exits')
        for q, tm in itertools.product(QS, T_MULT):
            x = run_rule(days, probs, 'dev', side, q, theta * 1e4, None, int(tm * H))
            sc = score(x)
            if sc:
                rows.append({'symbol': s, 'side': 'short' if side < 0 else 'long', 'theta': theta, 'H': H,
                             'q': q, 'T_mult': tm, **sc})
gr = pd.DataFrame(rows)
gr['per_trade'] = gr.total / gr.trades
gr.to_csv('results/exits/dev_grid_nostop.csv', index=False)
print(gr.groupby('theta')[['tp_rate', 'per_trade', 'mean_day']].median().round(3))
print('stable & positive:', int((gr.stable & (gr.mean_day > 0)).sum()), 'of', len(gr))
print(gr.sort_values('per_trade', ascending=False).head(10)
      [['symbol', 'side', 'theta', 'H', 'q', 'T_mult', 'trades', 'tp_rate', 'per_trade', 'h1', 'h2', 't_stat']]
      .round(3).to_string(index=False))
