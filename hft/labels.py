"""Labels on the 1-second grid. Rows whose horizon runs past the session end get NaN."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def _future_windows(x: np.ndarray, H: int) -> np.ndarray:
    """Row t -> x[t+1 : t+H+1]; rows without a full window are padded with NaN."""
    pad = np.r_[x[1:], np.full(H, np.nan)]
    return sliding_window_view(pad, H)[:len(x)]


def drop_label(g, H: int, theta: float = 0.001) -> np.ndarray:
    """User's label: 1 if best ask falls to <= bid_t * (1 - theta) within (t, t+H]."""
    w = _future_windows(g.min_ask.to_numpy(), H)
    y = (np.nanmin(w, axis=1) <= g.bid1.to_numpy() * (1 - theta)).astype(float)
    y[len(g) - H:] = np.nan
    return y


def first_touch(g, H: int, theta: float = 0.001):
    """Seconds until the long target (bid >= ask_t(1+theta)) and the short target
    (ask <= bid_t(1-theta)) are first hit; H+1 if not hit within H."""
    up = _future_windows(g.max_bid.to_numpy(), H) >= (g.ask1.to_numpy() * (1 + theta))[:, None]
    dn = _future_windows(g.min_ask.to_numpy(), H) <= (g.bid1.to_numpy() * (1 - theta))[:, None]
    t_up = np.where(up.any(1), up.argmax(1) + 1, H + 1)
    t_dn = np.where(dn.any(1), dn.argmax(1) + 1, H + 1)
    return t_up, t_dn


def triple_barrier_label(g, H: int, theta: float = 0.001) -> np.ndarray:
    """+1 long target first, -1 short target first, 0 neither (or both in the same second)."""
    t_up, t_dn = first_touch(g, H, theta)
    y = np.where(t_up < t_dn, 1.0, np.where(t_dn < t_up, -1.0, 0.0))
    y[len(g) - H:] = np.nan
    return y
