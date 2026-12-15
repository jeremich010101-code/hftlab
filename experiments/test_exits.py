"""Hand-checked cases for hft.exits.bracket on a synthetic grid."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hft.exits import bracket


def grid(mids):
    m = np.asarray(mids, dtype=float)
    g = pd.DataFrame({'mid': m, 'bid1': m - 0.005, 'ask1': m + 0.005})
    prev = np.r_[m[0], m[:-1]]
    g['min_ask'] = np.fmin(prev, m) + 0.005
    g['max_bid'] = np.fmax(prev, m) - 0.005
    return g


# long, price rises 20 bps -> TP at +10 bps, maker exit: net = gross - 4 (entry taker) - 0
g = grid([100, 100, 100.05, 100.10, 100.20, 100.20])
r = bracket(g, [0], +1, tp_bps=10, sl_bps=10, T=4, latency=0)
assert r['kind'][0] == 0, r
gross = (np.ceil(100.005 * 1.001 / 0.01) * 0.01 - 100.005) / 100.005 * 1e4
assert np.isclose(r['net'][0], gross - 4), (r['net'], gross)

# long, price falls 20 bps -> stop at bid, both fees taker
g = grid([100, 100, 99.95, 99.80, 99.80, 99.80])
r = bracket(g, [0], +1, tp_bps=10, sl_bps=10, T=4, latency=0)
assert r['kind'][0] == 1
assert np.isclose(r['net'][0], (99.795 - 100.005) / 100.005 * 1e4 - 8), r['net']

# flat price -> time exit after T seconds, crosses the spread twice
g = grid([100] * 10)
r = bracket(g, [0], -1, tp_bps=10, sl_bps=10, T=5, latency=0)
assert r['kind'][0] == 2 and r['exit_row'][0] == 5
assert np.isclose(r['net'][0], -(100.005 - 99.995) / 99.995 * 1e4 - 8), r['net']

# one position at a time: second signal inside the first trade is skipped
r = bracket(g, [0, 2, 6], -1, tp_bps=10, sl_bps=10, T=5, latency=0)
assert list(r['row']) == [0, 6], r['row']
print('exits OK')
