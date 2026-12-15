import sys, numpy as np
sys.path.insert(0, '.')
from hft.data import build_grid
from hft.backtest import simulate
from hft.labels import drop_label
g = build_grid('data/order_book_3_2014_1_2.csv', 'data/CN_Futures_2014.01.02.csv')
H=300; rows=np.arange(0,len(g)-H-1,10)
tr=simulate(g,rows,-1,H,mode='time',fee=0,slip=0)
manual=g.bid1.values[rows]-g.ask1.values[rows+H]
assert np.allclose(tr['gross'],manual); print('time-exit short OK; mean gross', manual.mean().round(3))
tr=simulate(g,rows,-1,H,mode='tp',fee=0,slip=0)
y=drop_label(g,H)[rows]
hit=tr['exit_row']<tr['row']+H
print('tp fills vs label agreement', (hit==(y==1)).mean().round(4), ' TP gross when filled', np.unique(tr['gross'][hit]))
tr2=simulate(g,rows,-1,H,mode='time',fee=1.5,slip=1)
assert np.allclose(tr2['net'], manual-2*5-3); print('costs OK')
tr3=simulate(g,rows,-1,H,mode='time',fee=0,one_position=True); print('one-position trades', len(tr3['net']), 'vs', len(rows))
