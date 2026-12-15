"""Bracket exits in bps: take-profit (resting limit, maker fee), stop-loss (market, taker fee)
and time limit (market, taker fee). Works on any 1-second grid with bid1/ask1/min_ask/max_bid.

Stop is checked on the touchable side within each second (worst case: if TP and SL are both
reachable in the same second, the stop is assumed to fill first).
"""
import numpy as np


def bracket(g, signal_rows, side, tp_bps, sl_bps, T, taker_bps=4.0, maker_bps=0.0, slip_ticks=0.0,
            tick=0.01, latency=1, one_position=True):
    """side: +1 long / -1 short. tp_bps / sl_bps relative to the entry price (sl_bps=None: no stop).
    Returns per-trade arrays: row, exit_row, net (bps), kind (0 = TP, 1 = SL, 2 = time)."""
    rows = np.asarray(signal_rows, dtype=int)
    bid, ask = g.bid1.to_numpy(), g.ask1.to_numpy()
    lo_ask, hi_bid = g.min_ask.to_numpy(), g.max_bid.to_numpy()
    n = len(g)
    out_r, out_x, out_net, out_k = [], [], [], []
    busy = -1
    for t in rows:
        e = t + latency
        if e >= n - 1 or (one_position and t <= busy):
            continue
        end = min(e + T, n - 1)
        if side > 0:
            entry = ask[e] + slip_ticks * tick
            tp = np.ceil(entry * (1 + tp_bps / 1e4) / tick) * tick
            fav = hi_bid[e + 1:end + 1] >= tp                     # our sell limit gets lifted
            adv = (bid[e + 1:end + 1] <= entry * (1 - sl_bps / 1e4)) if sl_bps else None
            adv_px = lambda j: bid[j] - slip_ticks * tick
        else:
            entry = bid[e] - slip_ticks * tick
            tp = np.floor(entry * (1 - tp_bps / 1e4) / tick) * tick
            fav = lo_ask[e + 1:end + 1] <= tp
            adv = (ask[e + 1:end + 1] >= entry * (1 + sl_bps / 1e4)) if sl_bps else None
            adv_px = lambda j: ask[j] + slip_ticks * tick
        i_tp = int(np.argmax(fav)) if fav.any() else 10 ** 9
        i_sl = int(np.argmax(adv)) if adv is not None and adv.any() else 10 ** 9
        if i_sl <= i_tp and i_sl < 10 ** 9:
            x, px, kind, fee = e + 1 + i_sl, adv_px(e + 1 + i_sl), 1, taker_bps
        elif i_tp < 10 ** 9:
            x, px, kind, fee = e + 1 + i_tp, tp, 0, maker_bps
        else:
            x, px, kind, fee = end, adv_px(end), 2, taker_bps
        gross = side * (px - entry) / entry * 1e4
        out_r.append(t); out_x.append(x); out_net.append(gross - taker_bps - fee); out_k.append(kind)
        busy = x
    return {'row': np.array(out_r), 'exit_row': np.array(out_x), 'net': np.array(out_net),
            'kind': np.array(out_k)}
