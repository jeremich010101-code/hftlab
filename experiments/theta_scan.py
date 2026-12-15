"""Base rates and perfect-foresight economics of the drop label for several targets."""
import sys, numpy as np
sys.path.insert(0, '.')
from hft.data import build_grid
from hft.labels import drop_label
from hft.backtest import simulate, summarize
g = build_grid('data/order_book_3_2014_1_2.csv', 'data/CN_Futures_2014.01.02.csv')
print(f'target in points at mid {g.mid.mean():.0f}:', {th: round(g.mid.mean()*th, 1) for th in (0.001, 0.002, 0.003)})
for th in (0.001, 0.002, 0.003):
    for H in (60, 120, 300, 600, 900, 1200, 1800):
        y = drop_label(g, H, th)
        rows = np.arange(1809, len(g) - H, 10)
        pos = np.nanmean(y[rows])
        sig = rows[y[rows] == 1]
        win = summarize(simulate(g, sig, -1, H, th, 'tp', fee=1.5))['net_per_trade']
        miss = rows[y[rows] == 0]
        loss = summarize(simulate(g, miss, -1, H, th, 'tp', fee=1.5))['net_per_trade']
        be = -loss / (win - loss) if win == win and loss < 0 else np.nan
        print(f'theta={th:.3f} H={H:5d}  pos={pos:.3f}  n_pos={len(sig):4d}  win/trade={win:6.2f}  loss/trade(wrong)={loss:6.2f}  break-even precision={be:.2f}')
