"""Features on the 1-second grid. Every feature at row t uses data up to the end of second t only.

Two sets:
  original_features : faithful re-implementation of the repo's 64 factors (30 rise ratios with
                      6-20.5 min lookbacks on Ask1, 17 depth ratios, 17 OBIs over 3 levels)
  short_features    : redesigned set, lookbacks 5-300 s, matched to 30-600 s horizons
"""
import numpy as np
import pandas as pd

WEIGHTS = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (.9, .1, 0), (.8, .2, 0), (.7, .3, 0), (.6, .4, 0),
           (.5, .5, 0), (.7, .2, .1), (.5, .3, .2), (1, 1, 1), (.1, .9, 0), (.2, .8, 0),
           (.3, .7, 0), (.4, .6, 0), (.1, .2, .7), (.2, .3, .5)]   # (10,90,1) typo fixed to (10,90,0)


def _weighted_depth(g, w):
    a = w[0] * g.aq1 + w[1] * g.aq2 + w[2] * g.aq3
    b = w[0] * g.bq1 + w[1] * g.bq2 + w[2] * g.bq3
    return a, b


def _ret(x: pd.Series, L: int) -> pd.Series:
    """Return over L seconds; during warm-up use the session's first value (as the original did)."""
    return (x / x.shift(L).fillna(x.iloc[0]) - 1) * 100


def original_features(g: pd.DataFrame) -> pd.DataFrame:
    f = {}
    for k, L in enumerate(range(360, 1230 + 1, 30)):          # 6 .. 20.5 min
        f[f'rise_{L}'] = _ret(g.ask1, L)
    for w in WEIGHTS:
        a, b = _weighted_depth(g, w)
        tag = ''.join(str(int(round(x * 10))) for x in w)
        f[f'dr_{tag}'] = a / b.replace(0, np.nan)
        f[f'obi_{tag}'] = (a - b) / (a + b).replace(0, np.nan)
    return pd.DataFrame(f).replace([np.inf, -np.inf], np.nan).fillna(0)


def short_features(g: pd.DataFrame) -> pd.DataFrame:
    f = {}
    mid = g.mid
    spread = g.ask1 - g.bid1
    # momentum on mid (bps), multiple short scales
    for L in (5, 10, 30, 60, 120, 300):
        f[f'ret_{L}'] = (mid / mid.shift(L).fillna(mid.iloc[0]) - 1) * 1e4
    # book shape at the current second
    for w, tag in (((1, 0, 0), 'l1'), ((.6, .3, .1), 'l123w'), ((1, 1, 1), 'l123')):
        a, b = _weighted_depth(g, w)
        f[f'obi_{tag}'] = (b - a) / (a + b).replace(0, np.nan)          # >0 = bid heavier
        f[f'logdr_{tag}'] = np.log((b + 1) / (a + 1))
    micro = (g.bid1 * g.aq1 + g.ask1 * g.bq1) / (g.aq1 + g.bq1).replace(0, np.nan)
    f['micro_dev'] = (micro - mid) / spread.replace(0, np.nan)          # in spreads, ~[-0.5,0.5]
    f['spread_ticks'] = spread / 5.0
    f['obi_l1_ma10'] = f['obi_l1'].rolling(10, min_periods=1).mean()
    f['obi_l1_ma60'] = f['obi_l1'].rolling(60, min_periods=1).mean()
    # order flow imbalance and trade flow, normalised by depth / volume
    depth = (g.aq1 + g.bq1).rolling(60, min_periods=1).mean()
    for L in (5, 10, 30, 60, 300):
        f[f'ofi_{L}'] = g.ofi.rolling(L, min_periods=1).sum() / depth
    if 'signed_vol' in g:
        for L in (10, 30, 60, 300):
            sv = g.signed_vol.rolling(L, min_periods=1).sum()
            v = g.volume.rolling(L, min_periods=1).sum()
            f[f'tfi_{L}'] = sv / v.replace(0, np.nan)
            f[f'vol_{L}'] = np.log1p(v)
    # realised volatility and activity
    r1 = mid.diff().fillna(0)
    for L in (30, 60, 300):
        f[f'rv_{L}'] = np.sqrt((r1 ** 2).rolling(L, min_periods=1).sum())
        f[f'nticks_{L}'] = np.log1p(g.n_ticks.rolling(L, min_periods=1).sum())
    # distance to rolling high / low (bps)
    for L in (60, 300):
        f[f'dhi_{L}'] = (mid / mid.rolling(L, min_periods=1).max() - 1) * 1e4
        f[f'dlo_{L}'] = (mid / mid.rolling(L, min_periods=1).min() - 1) * 1e4
    f['tod'] = (g.sec - 9 * 3600) / 3600.0
    return pd.DataFrame(f).replace([np.inf, -np.inf], np.nan).fillna(0)
