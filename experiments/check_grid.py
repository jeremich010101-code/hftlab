import sys, time, numpy as np, pandas as pd
sys.path.insert(0, '.')
from hft.data import build_grid
from hft.labels import drop_label, triple_barrier_label
from hft.features import original_features, short_features
t0=time.time()
g = build_grid('data/order_book_3_2014_1_2.csv', 'data/CN_Futures_2014.01.02.csv')
print('grid', g.shape, '%.1fs'%(time.time()-t0)); print(g.iloc[[0,1,3600,9000,-1]][['sec','bid1','ask1','min_ask','max_bid','ofi','n_ticks','signed_vol','volume']].to_string())
print('spread pts', (g.ask1-g.bid1).value_counts().head().to_dict())
print('0.1% of price ~', round(g.mid.mean()*0.001,2),'pts =', round(g.mid.mean()*0.001/5,2),'ticks')
for H in (30,60,120,300,600):
    y=drop_label(g,H); tb=triple_barrier_label(g,H)
    print(f'H={H:4d}  drop>=0.1% pos={np.nanmean(y):.3f}   TB up/flat/dn = {np.nanmean(tb==1):.3f}/{np.nanmean(tb==0):.3f}/{np.nanmean(tb==-1):.3f}')
fo=original_features(g); fs=short_features(g); print('feat', fo.shape, fs.shape, 'nan', fo.isna().sum().sum(), fs.isna().sum().sum())
