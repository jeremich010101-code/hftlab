"""Vectorised bracket-trade outcomes on decision rows (labels and their trade value in one pass).

For row t: enter at the touch (long buys ask_t, short sells bid_t), take profit at entry*(1 +- tp)
(maker limit), stop at entry*(1 -+ sl) (market), otherwise exit at the touch at t+H (market).
A take-profit and a stop in the same second count as a stop (conservative).
Returns bps relative to entry; fees: taker on entry and on market exits, maker on take-profit.
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def windows(x, rows, H):
    """x[t+1 : t+H+1] for each t in rows (all rows must satisfy t+H < len(x))."""
    return sliding_window_view(x[1:], H)[rows]


def bracket(g, rows, side, H, tp, sl=None, taker_bps=4.0, maker_bps=0.0):
    """tp, sl: fractions (scalar or per-row arrays); sl=None -> no stop.
    Returns dict: hit_tp (bool), first (0 tp, 1 sl, 2 time), gross, net (bps), i_exit (exit second
    = t + 1 + i_exit)."""
    rows = np.asarray(rows)
    spread = (g.ask1 - g.bid1).to_numpy()
    tp = np.broadcast_to(np.asarray(tp, float), rows.shape)[:, None]
    if side > 0:
        e = g.ask1.to_numpy()[rows][:, None]
        fav = windows(g.max_bid.to_numpy(), rows, H)                    # best bid reached
        adv = windows((g.min_ask - spread).to_numpy(), rows, H)          # worst bid reached
        hit_tp = fav >= e * (1 + tp)
        hit_sl = adv <= e * (1 - np.broadcast_to(np.asarray(sl, float), rows.shape)[:, None]) \
            if sl is not None else np.zeros_like(hit_tp)
        px_end = g.bid1.to_numpy()[rows + H]
    else:
        e = g.bid1.to_numpy()[rows][:, None]
        fav = windows(g.min_ask.to_numpy(), rows, H)
        adv = windows((g.max_bid + spread).to_numpy(), rows, H)
        hit_tp = fav <= e * (1 - tp)
        hit_sl = adv >= e * (1 + np.broadcast_to(np.asarray(sl, float), rows.shape)[:, None]) \
            if sl is not None else np.zeros_like(hit_tp)
        px_end = g.ask1.to_numpy()[rows + H]
    big = H + 1
    i_tp = np.where(hit_tp.any(1), hit_tp.argmax(1), big)
    i_sl = np.where(hit_sl.any(1), hit_sl.argmax(1), big)
    first = np.where((i_tp < big) & (i_tp < i_sl), 0, np.where(i_sl < big, 1, 2))
    e = e[:, 0]
    r_time = side * (px_end / e - 1) * 1e4
    r_sl = -np.broadcast_to(np.asarray(sl if sl is not None else 0, float), rows.shape) * 1e4
    gross = np.select([first == 0, first == 1], [tp[:, 0] * 1e4, r_sl], r_time)
    net = gross - taker_bps - np.where(first == 0, maker_bps, taker_bps)
    i_exit = np.select([first == 0, first == 1], [i_tp, i_sl], H - 1)
    return {'hit_tp': first == 0, 'first': first, 'gross': gross, 'net': net, 'r_time': r_time,
            'i_exit': i_exit}
