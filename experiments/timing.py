import sys, time, numpy as np
sys.path.insert(0, '.')
from hft.data import build_grid
from hft.labels import drop_label
from hft.features import short_features
from hft.walkforward import _orig_window
g = build_grid('data/order_book_3_2014_1_2.csv', 'data/CN_Futures_2014.01.02.csv')
X = short_features(g).values.astype(np.float32); y = drop_label(g, 600)
for s in (3000, 6000):
    t=time.time(); r=_orig_window(X,y,s,1800,10,600,False); print(r['best'], r['cv'], r['pred'], '%.2fs'%(time.time()-t))
