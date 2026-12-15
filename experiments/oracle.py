"""Upper bound: a perfect-foresight short on the drop label, traded like Plan A (time exit / TP)."""
import sys, numpy as np
sys.path.insert(0, '.')
from hft.data import build_grid
from hft.labels import drop_label
from hft.backtest import simulate, summarize
g = build_grid('data/order_book_3_2014_1_2.csv', 'data/CN_Futures_2014.01.02.csv')
print('mean spread pts', round((g.ask1-g.bid1).mean(),2), '| round-trip cost = spread + 2*1.5 fee')
for H in (30,60,120,300,600):
    y = drop_label(g, H); rows = np.arange(1800+9, len(g)-H, 10); sig = rows[y[rows]==1]
    a = summarize(simulate(g, sig, -1, H, mode='time', fee=1.5)); b = summarize(simulate(g, sig, -1, H, mode='tp', fee=1.5))
    mid = g.mid.values; mv = np.abs(mid[H:]-mid[:-H]).mean()
    print(f'H={H:4d} mean|mid move|={mv:5.2f}pts  ORACLE trades={a["trades"]:4d} net/trade time={a["net_per_trade"]:.2f} tp={b["net_per_trade"]:.2f}')
