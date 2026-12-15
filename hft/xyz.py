"""Hyperliquid xyz:SP500 perp from cryptohftdata (download_data.py -> data/cryptohftdata/).

Sources and their quirks (checked 2026-11-03):
  orderbook      20-level snapshots every ~5.4 s; 761 snapshots stored twice (same event_time,
                 two received_time) -> keep the first copy. Received ~1.15 s after event_time.
  trades         every trade, trade_time = exchange ms, received ~0.4 s later.
                 is_buyer_maker True = sell aggressor (trade printed at the bid).
  mark_price     every ~15 s: mark, index (oracle), funding. event_time is ns before
                 2026-10-05 16:00 and ms after, and equal to received_time -> use received_time.
  open_interest  same rows/clock as mark_price, but the file is not sorted.
  ticker         empty.
price/quantity columns are strings. All clocks are converted to int64 ms here.
"""
import numpy as np
import pandas as pd

LEVELS = 20


def _ms(ns):
    return (np.asarray(ns, dtype=np.int64) // 10 ** 6)


def load_book(path, levels=LEVELS):
    b = pd.read_parquet(path, columns=['received_time', 'event_time', 'side', 'price', 'quantity',
                                       'order_count'])
    b = b.sort_values('received_time', kind='stable')
    b = b.drop_duplicates(['event_time', 'side', 'price'], keep='first')
    b['price'] = b.price.astype(float)
    b['quantity'] = b.quantity.astype(float)
    recv = b.groupby('event_time').received_time.min()
    out = {'t_ex': recv.index.to_numpy(np.int64), 't_rx': _ms(recv.to_numpy())}
    for side, asc, k in (('bid', False, 'b'), ('ask', True, 'a')):
        x = b[b.side == side].sort_values(['event_time', 'price'], ascending=[True, asc])
        x['lvl'] = x.groupby('event_time').cumcount()
        x = x[x.lvl < levels]
        for col, name in (('price', 'p'), ('quantity', 'q'), ('order_count', 'n')):
            out[k + name] = (x.pivot(index='event_time', columns='lvl', values=col)
                             .reindex(recv.index).to_numpy(float))
    return out


def load_trades(path):
    t = pd.read_parquet(path, columns=['received_time', 'trade_time', 'price', 'quantity',
                                       'is_buyer_maker'])
    return pd.DataFrame({'t_ex': t.trade_time.to_numpy(np.int64), 't_rx': _ms(t.received_time),
                         'price': t.price.astype(float).to_numpy(),
                         'qty': t.quantity.astype(float).to_numpy(),
                         'sign': np.where(t.is_buyer_maker.to_numpy(), -1, 1)})


def load_mark(path):
    m = pd.read_parquet(path, columns=['received_time', 'mark_price', 'index_price', 'funding_rate'])
    m = pd.DataFrame({'t_rx': _ms(m.received_time), 'mark': m.mark_price.astype(float),
                      'index': m.index_price.astype(float), 'funding': m.funding_rate.astype(float)})
    return m.sort_values('t_rx', kind='stable').reset_index(drop=True)


def load_oi(path):
    o = pd.read_parquet(path, columns=['received_time', 'sum_open_interest'])
    o = pd.DataFrame({'t_rx': _ms(o.received_time), 'oi': o.sum_open_interest.astype(float)})
    return o.sort_values('t_rx', kind='stable').reset_index(drop=True)


def asof(t_src, t_query):
    """Index of the last source row with t_src <= t_query (-1 if none). t_src sorted."""
    return np.searchsorted(t_src, t_query, side='right') - 1
