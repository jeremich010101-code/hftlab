"""Random-entry test restricted to the same time span as the model's shorts (block-shuffled)."""
import sys, pickle, numpy as np
sys.path.insert(0, '.')
from hft.data import build_grid
from hft.backtest import simulate, summarize
g = build_grid('data/order_book_3_2014_1_2.csv', 'data/CN_Futures_2014.01.02.csv')
for th, feat, H in [(0.003, 'short', 1200), (0.003, 'original', 900), (0.003, 'original', 1200)]:
    o = pickle.load(open(f'results/planA_th{th}/A_{feat}_H{H}_purged_th{th}.pkl', 'rb'))
    dec, pred = o['dec_rows'], o['dec_pred']
    sig = dec[pred == 1]
    span = dec[(dec >= sig.min()) & (dec <= sig.max())]
    m = summarize(simulate(g, sig, -1, H, th, 'time', 1.5))
    always = summarize(simulate(g, span, -1, H, th, 'time', 1.5))
    rng = np.random.default_rng(0)
    rnd = [summarize(simulate(g, np.sort(rng.choice(span, len(sig), replace=False)), -1, H, th, 'time', 1.5))['net_pts'] for _ in range(300)]
    # circular shift of the model's signal pattern inside the span keeps its clustering
    sp = pred[(dec >= sig.min()) & (dec <= sig.max())]
    shifts = [summarize(simulate(g, span[np.roll(sp, k) == 1], -1, H, th, 'time', 1.5))['net_pts'] for k in range(30, len(sp), 30)]
    hh = lambda r: f"{g.sec.values[r]//3600}:{g.sec.values[r]%3600//60:02d}"
    print(f"th={th} {feat:8s} H={H}: shorts {hh(sig.min())}-{hh(sig.max())}  model {m['net_pts']:5.0f}/{m['trades']} | always-short in span {always['net_pts']:6.0f} ({always['net_per_trade']:.2f}/tr) "
          f"| random in span median {np.median(rnd):5.0f} p={np.mean(np.array(rnd)>=m['net_pts']):.2f} | shifted pattern median {np.median(shifts):5.0f} p={np.mean(np.array(shifts)>=m['net_pts']):.2f}")
