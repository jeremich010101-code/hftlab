"""Trade simulation on the 1-second grid. Prices in index points; 1 point = US$1 per contract.

Costs (per contract, per side): `fee` points + `slip` ticks of slippage on every market order.
Entry is a market order at row t+latency (sell at bid1 for shorts, buy at ask1 for longs).
"""
import numpy as np

from .data import TICK


def _exit_px(g, e, H, side, theta, mode, entry, tick=TICK):
    """Return (exit_index, exit_price, is_market_exit) for one trade entered at row e."""
    n = len(g)
    end = min(e + H, n - 1)
    if mode == 'tp':
        if side < 0:      # short: resting buy limit at entry*(1-theta) on the tick grid
            P = np.floor(entry * (1 - theta) / tick) * tick
            hit = np.flatnonzero(g.min_ask.values[e + 1:end + 1] <= P)
        else:             # long: resting sell limit at entry*(1+theta)
            P = np.ceil(entry * (1 + theta) / tick) * tick
            hit = np.flatnonzero(g.max_bid.values[e + 1:end + 1] >= P)
        if len(hit):
            return e + 1 + hit[0], P, False
    if mode == 'barrier':   # take profit and stop loss both at +-theta, time exit otherwise
        tp = entry * (1 + side * theta)
        sl = entry * (1 - side * theta)
        if side < 0:
            a = g.min_ask.values[e + 1:end + 1]; b = g.ask1.values[e + 1:end + 1]
            P = np.floor(tp / tick) * tick
            k_tp = np.flatnonzero(a <= P); k_sl = np.flatnonzero(b >= sl)
        else:
            a = g.max_bid.values[e + 1:end + 1]; b = g.bid1.values[e + 1:end + 1]
            P = np.ceil(tp / tick) * tick
            k_tp = np.flatnonzero(a >= P); k_sl = np.flatnonzero(b <= sl)
        i_tp = k_tp[0] if len(k_tp) else 10 ** 9
        i_sl = k_sl[0] if len(k_sl) else 10 ** 9
        if i_tp < 10 ** 9 and i_tp <= i_sl:
            return e + 1 + i_tp, P, False
        if i_sl < 10 ** 9:
            j = e + 1 + i_sl
            return j, (g.ask1.values[j] if side < 0 else g.bid1.values[j]), True
    px = g.ask1.values[end] if side < 0 else g.bid1.values[end]
    return end, px, True


def simulate(g, signal_rows, side, H, theta=0.001, mode='time', fee=1.5, slip=0.0,
             latency=0, one_position=False):
    """Simulate trades for each signal row. side: -1 short, +1 long (scalar or per-signal array).

    one_position=False reproduces the "open one every decision" strategy (overlapping trades).
    Returns a dict of per-trade arrays.
    """
    signal_rows = np.asarray(signal_rows, dtype=int)
    sides = np.broadcast_to(np.asarray(side), signal_rows.shape)
    out = {'row': [], 'side': [], 'exit_row': [], 'gross': [], 'net': []}
    busy_until = -1
    n = len(g)
    for t, s in zip(signal_rows, sides):
        e = t + latency
        if e >= n - 1 or (one_position and t <= busy_until):
            continue
        # adverse slippage: shorts sell lower / buy back higher, longs the reverse
        entry = (g.bid1.values[e] if s < 0 else g.ask1.values[e]) + s * slip * TICK
        x, px, mkt = _exit_px(g, e, H, s, theta, mode, entry)
        if mkt:
            px -= s * slip * TICK
        gross = s * (px - entry)
        out['row'].append(t); out['side'].append(s); out['exit_row'].append(x)
        out['gross'].append(gross); out['net'].append(gross - 2 * fee)
        busy_until = x
    return {k: np.asarray(v) for k, v in out.items()}


def summarize(tr, label=''):
    n = len(tr['net'])
    if n == 0:
        return {'label': label, 'trades': 0, 'net_pts': 0.0, 'net_per_trade': np.nan,
                'gross_per_trade': np.nan, 'hit_rate': np.nan}
    return {'label': label, 'trades': n, 'net_pts': float(tr['net'].sum()),
            'net_per_trade': float(tr['net'].mean()), 'gross_per_trade': float(tr['gross'].mean()),
            'hit_rate': float((tr['net'] > 0).mean())}


def simulate_bps(g, signal_rows, side, H, theta=0.001, mode='time', taker_bps=4.0, maker_bps=0.0,
                 slip_ticks=0.0, latency=0, one_position=False, tick=0.01):
    """As simulate(), but returns P&L in bps of the entry price. Entry is a market (taker) order;
    a take-profit fill at the resting limit pays the maker fee, any market exit the taker fee."""
    signal_rows = np.asarray(signal_rows, dtype=int)
    sides = np.broadcast_to(np.asarray(side), signal_rows.shape)
    out = {'row': [], 'side': [], 'exit_row': [], 'gross': [], 'net': []}
    busy_until = -1
    n = len(g)
    bid, ask = g.bid1.values, g.ask1.values
    for t, s in zip(signal_rows, sides):
        e = t + latency
        if e >= n - 1 or (one_position and t <= busy_until):
            continue
        entry = (bid[e] if s < 0 else ask[e]) + s * slip_ticks * tick
        x, px, mkt = _exit_px(g, e, H, s, theta, mode, entry, tick)
        if mkt:
            px -= s * slip_ticks * tick
        gross = s * (px - entry) / entry * 1e4
        fees = taker_bps + (taker_bps if mkt else maker_bps)
        out['row'].append(t); out['side'].append(s); out['exit_row'].append(x)
        out['gross'].append(gross); out['net'].append(gross - fees)
        busy_until = x
    return {k: np.asarray(v) for k, v in out.items()}
