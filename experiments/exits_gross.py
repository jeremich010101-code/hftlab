"""Dev-only diagnostic: same bracket exits with zero fees, to separate signal edge from cost."""
import itertools, os, pickle, sys
import numpy as np, pandas as pd
sys.path.insert(0, '.'); sys.path.insert(0, 'experiments')
import run_binance as rb
from hft.exits import bracket
rows = []
for s in ('SPYUSDT', 'QQQUSDT'):
    days = rb.load(s, 'results/binance')
    for th, H, side in itertools.product((0.001, 0.002), (300, 900, 1800), (-1, 1)):
        probs = pickle.load(open(f'results/exits/probs_{s}_{"short" if side < 0 else "long"}_th{th}_H{H}.pkl', 'rb'))
        for q in (0.95, 0.99):
            for fee in (0.0, 4.0):
                net, n = [], 0
                rnd = []
                rng = np.random.default_rng(0)
                for d, r in probs.items():
                    if r['split'] != 'dev':
                        continue
                    g = days[d][0]
                    sig = r['rows'][r['p'] >= r['thr'][q]]
                    tr = bracket(g, sig, side, th * 1e4, th * 1e4, H, taker_bps=fee)
                    net += list(tr['net'])
                    if fee == 0 and len(sig):
                        rr = bracket(g, np.sort(rng.choice(r['rows'][:-H], min(len(sig), len(r['rows']) - H), replace=False)),
                                     side, th * 1e4, th * 1e4, H, taker_bps=0)
                        rnd += list(rr['net'])
                net = np.array(net)
                rows.append({'sym': s[:3], 'side': 'short' if side < 0 else 'long', 'th': th, 'H': H, 'q': q, 'fee': fee,
                             'trades': len(net), 'bps_per_trade': net.mean() if len(net) else np.nan,
                             'random_bps_per_trade': np.mean(rnd) if rnd else np.nan})
d = pd.DataFrame(rows)
p = d.pivot_table(index=['sym', 'side', 'th', 'H', 'q'], columns='fee', values=['bps_per_trade', 'trades'])
p['random_0fee'] = d[d.fee == 0].set_index(['sym', 'side', 'th', 'H', 'q']).random_bps_per_trade
print(p.round(2).to_string())
z = d[d.fee == 0]
print('\nzero-fee configs with positive bps/trade:', (z.bps_per_trade > 0).sum(), '/', len(z))
print('median gross bps/trade, model vs random (zero fee):', round(z.bps_per_trade.median(), 2), round(z.random_bps_per_trade.median(), 2))
