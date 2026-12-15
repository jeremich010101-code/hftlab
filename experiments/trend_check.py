"""Is the Plan A edge signal or trend? Compare model shorts with (a) shorting at random rows
with the same count, (b) a trend rule: short if the mid fell over the last L seconds.
Also split PnL by half of the OOS period."""
import sys, pickle, numpy as np
sys.path.insert(0, '.')
from hft.data import build_grid
from hft.backtest import simulate, summarize
g = build_grid('data/order_book_3_2014_1_2.csv', 'data/CN_Futures_2014.01.02.csv')
mid = g.mid.values
for th, feat, H in [(0.003, 'short', 1200), (0.003, 'original', 900), (0.003, 'original', 1200), (0.002, 'original', 1200)]:
    o = pickle.load(open(f'results/planA_th{th}/A_{feat}_H{H}_purged_th{th}.pkl', 'rb'))
    dec, sig = o['dec_rows'], o['dec_rows'][o['dec_pred'] == 1]
    m = summarize(simulate(g, sig, -1, H, th, 'time', 1.5))
    rng = np.random.default_rng(0)
    rnd = [summarize(simulate(g, np.sort(rng.choice(dec, len(sig), replace=False)), -1, H, th, 'time', 1.5))['net_pts'] for _ in range(200)]
    p = (np.array(rnd) >= m['net_pts']).mean()
    best_tr = max(((L, summarize(simulate(g, dec[(dec >= L) & (mid[dec] < mid[np.maximum(dec - L, 0)])], -1, H, th, 'time', 1.5))) for L in (300, 600, 1200)), key=lambda x: x[1]['net_pts'])
    half = dec[len(dec) // 2]
    tr = simulate(g, sig, -1, H, th, 'time', 1.5)
    h1, h2 = tr['net'][tr['row'] < half].sum(), tr['net'][tr['row'] >= half].sum()
    print(f"th={th} {feat:8s} H={H}: model net={m['net_pts']:6.0f} ({m['trades']} tr) | random same-count: median {np.median(rnd):6.0f}, p(random>=model)={p:.2f} "
          f"| trend rule L={best_tr[0]}: net={best_tr[1]['net_pts']:6.0f} ({best_tr[1]['trades']} tr) | 1st half {h1:5.0f} / 2nd half {h2:5.0f}")
print('decision period:', g.sec.values[dec[0]]//3600, '->', g.sec.values[dec[-1]]/3600, 'h; mid from', mid[dec[0]], 'to', mid[dec[-1]])
