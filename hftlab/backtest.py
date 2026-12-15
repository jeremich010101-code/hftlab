"""Timestamp-faithful, snapshot-driven backtest of the short-entry policy, and of the mirrored long policy
used by the fall + rise combination (taker only). The rules below are written for a short; a long mirrors
them (buy into asks, sell into bids, target above / stop below the reference, pays positive funding).

Event ordering for one trade (all times on the dataset clock, ms):
  1. Signal at decision time t if score(t) >= threshold, no position limit is hit, the cooldown
     since the last exit has passed, and `min_entry_gap_s` has passed since the last entry signal.
  2. The entry order ARRIVES at t + latency_entry. entry_book = "next" (default): it fills against the first
     snapshot observed after both the signal and the arrival (no later than arrival + stale, else `entry_stale`);
     the fill time is that snapshot's time. entry_book = "asof" (runs before 2026-11-09): it fills against the
     last snapshot <= arrival (age <= stale). On thinned books "asof" can be the same stale snapshot the signal
     saw, while trade features already reflect later trades: a look-ahead leak into the fill price. A SELL walks the bid levels for `size`; visible depth < size gives a
     partial fill (or a rejection if partial fills are off).
  3. Reference price = entry fill VWAP (default) or the signal-time best bid.
     target_px = ref * (1 - target_bps/1e4); stop_px = ref * (1 + stop_bps/1e4), stop_bps = stop_mult * target.
  4. Every later snapshot u (time > fill time) is checked in order. The trigger price is the
     executable buy-to-cover price: depth-walked cover VWAP for the filled size (`vwap`, default) or the best
     ask (`touch`). Target if trigger < target_px. Stop if trigger >= stop_px. A snapshot can trigger
     only one of them because target_px < stop_px. Time exit at fill_time + time_exit.
     The first of these events wins. Ties at the same snapshot cannot happen. A time exit that
     coincides with a trigger snapshot counts as the trigger.
  5. The exit order arrives at event + latency_exit and fills by walking the ask levels of the book as of
     arrival. The exit fill can be worse (or better) than the trigger price: that difference is latency slippage.
     exit_fill = "exact" instead treats target/stop as resting bracket orders: a target/stop exit closes at
     exactly target_px / stop_px at the trigger snapshot (no exit latency, no depth walk). Time exits stay
     market orders. This is optimistic for stops (a real stop gaps through).
     exit_fill = "limit" (default for new runs since 2026-11-10: open with a market order, close at the target with a
     limit order): the take-profit is a resting LIMIT order at target_px, posted when the entry fills and live from
     fill time + latency_exit. It fills at exactly target_px at the first live snapshot whose trigger price is THROUGH
     the target (strict inequality, so merely touching the level is not a fill: a crude queue-position haircut), with
     the MAKER fee and no extra slippage. Stops and time exits stay market (taker) orders exactly as in "market".
     Fee per leg: entry = taker; target exit = maker in "limit" and "exact" (a resting order), taker in "market";
     stop and time exits = taker in every mode.
  6. Price paths between snapshots are unobserved. A barrier crossed and uncrossed between two
     snapshots is missed. Trades open across a snapshot gap > max_gap are flagged `gap_exposed`.
  7. Partition boundaries: a signal is taken only if its latest possible exit (t + latency_entry +
     time_exit + latency_exit) is before the partition end. Otherwise it is skipped (`boundary_skip`).
     So no trade crosses into another partition.

Costs (reported separately):
  * observed book impact = (best-price fill - depth-walked fill) * qty on both legs (inside gross);
  * extra slippage = extra_slippage_bps per side on notional (configured, on top of the observed impact);
  * fees = taker_bps on the entry and on market exits, maker_bps on resting target exits, on fill notional;
  * funding: Hyperliquid perps settle funding hourly. For every hour boundary while the position is
    open, a short receives rate * notional (pays if the rate is negative). The rate is the last
    recorded rate before the boundary (mark feed). The exact settlement formula is approximated (see README).
PnL is in quote currency (USD). Size: `size` contracts per trade (size_unit = contracts), or a fixed USD notional
(size_unit = usd) converted to contracts at the signal-time price (best bid for a short, best ask for a long);
the depth walk then uses that quantity, so the realised notional differs slightly from `size`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HOUR_MS = 3_600_000


def walk(prices: np.ndarray, qtys: np.ndarray, size: float):
    """Vectorised depth walk over rows. prices/qtys: [n, L] ordered best -> worst.
    Returns (vwap, filled_qty). NaN price levels count as zero depth."""
    p = np.nan_to_num(prices, nan=0.0)
    q = np.where(np.isnan(prices), 0.0, qtys)
    cq = np.cumsum(q, axis=1)
    prev = np.concatenate([np.zeros((len(q), 1)), cq[:, :-1]], axis=1)
    take = np.clip(size - prev, 0, q)
    filled = take.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        vwap = (take * p).sum(1) / filled
    return vwap, filled


def _asof(t_arr, x):
    return np.searchsorted(t_arr, x, side="right") - 1


def new_state() -> dict:
    return {"trades": [], "skipped": {"position_limit": 0, "cooldown": 0, "entry_gap": 0, "boundary_skip": 0, "entry_stale": 0, "no_depth": 0,
                                      "no_exit_book": 0}, "open_until": [], "last_exit": -10**18, "last_entry": -10**18, "candidates": 0}


def run(book: dict, sig_t: np.ndarray, sig_score: np.ndarray, sig_bid: np.ndarray, threshold: float, cfg: dict,
        part_end: int, stale_ms: float = 30_000, state: dict | None = None, sig_side: np.ndarray | None = None,
        sig_ask: np.ndarray | None = None) -> dict:
    """Simulate trades for signals (one chunk of a partition). book: dataset.load_book_window output covering
    every snapshot the chunk's trades can touch. `state` carries open positions / cooldown across chunks.

    sig_side: per-signal direction, -1 = short (default for every signal), +1 = long. Long trades mirror the
    short rules: BUY into asks at entry, SELL into bids to exit; target = ref*(1+tp), stop = ref*(1-stop);
    the trigger is the executable sell price (depth-walked bid VWAP, or best bid); a long PAYS positive funding.
    Position limit and cooldown are shared across both sides."""
    st = state if state is not None else new_state()
    bt = book["t"]
    n = len(bt)
    size = cfg["size"]
    usd_size = cfg.get("size_unit", "contracts") == "usd"
    tgt = cfg["target_bps"] / 1e4
    stop = None if cfg["stop_mult"] is None else cfg["stop_mult"] * cfg["target_bps"] / 1e4
    te_ms = int(cfg["time_exit_s"] * 1000)
    le, lx = int(cfg["latency_entry_ms"]), int(cfg["latency_exit_ms"])
    fee = cfg["fees"]["taker_bps"] / 1e4
    mk = cfg["fees"].get("maker_bps")
    maker_fee = fee if mk is None else mk / 1e4      # configs without maker_bps: maker = taker (old behaviour)
    xmode = cfg.get("exit_fill", "market")
    resting_tp = xmode in ("limit", "exact")         # target exit is a resting order -> maker fee
    xs = cfg["extra_slippage_bps"] / 1e4
    order = np.argsort(sig_t, kind="stable")
    sig_t, sig_score, sig_bid = sig_t[order], sig_score[order], sig_bid[order]
    sig_side = np.full(len(sig_t), -1, np.int8) if sig_side is None else np.asarray(sig_side)[order]
    sig_ask = sig_bid if sig_ask is None else np.asarray(sig_ask)[order]
    cand = np.flatnonzero(sig_score >= threshold)
    if n == 0:
        st["candidates"] += int(len(cand))
        st["skipped"]["entry_stale"] += int(len(cand))
        return st
    full = {}   # lazily computed full-size depth walks per exit side
    gaps = np.r_[0, np.diff(bt)]
    trades, skipped = st["trades"], st["skipped"]
    open_until: list[int] = st["open_until"]
    last_exit = st["last_exit"]
    last_entry = st.setdefault("last_entry", -10**18)
    skipped.setdefault("entry_gap", 0)
    st["candidates"] += int(len(cand))
    for i in cand:
        t = int(sig_t[i])
        side = int(sig_side[i])
        short = side < 0
        # entry walks the side we hit; exit walks the opposite side
        ep, eqty = (book["bp"], book["bq"]) if short else (book["ap"], book["aq"])
        xp, xqty = (book["ap"], book["aq"]) if short else (book["bp"], book["bq"])
        open_until = [x for x in open_until if x > t]
        if len(open_until) >= cfg["max_positions"]:
            skipped["position_limit"] += 1
            continue
        # cooldown counts from the most recent exit that has already happened (an open trade's future exit
        # must not block entries: that is the position limit's job)
        past_exits = [x for x in st.setdefault("exits", []) if x <= t]
        if cfg["cooldown_s"] > 0 and past_exits and t < max(past_exits) + cfg["cooldown_s"] * 1000:
            skipped["cooldown"] += 1
            continue
        if t < last_entry + cfg.get("min_entry_gap_s", 0) * 1000:
            skipped["entry_gap"] += 1
            continue
        if t + le + te_ms + lx >= part_end:
            skipped["boundary_skip"] += 1
            continue
        ta = t + le
        if cfg.get("entry_book", "asof") == "next":
            # first snapshot observed strictly after the signal AND at/after order arrival: the fill never uses a
            # book the signal already saw (on thinned books the as-of snapshot is seconds older than the trade
            # features, which leaks the next mid move into the fill price)
            k = max(int(np.searchsorted(bt, ta, side="left")), int(np.searchsorted(bt, t, side="right")))
            if k >= n or bt[k] - ta > stale_ms or bt[k] >= part_end:
                skipped["entry_stale"] += 1
                continue
            ta = int(bt[k])
        else:
            k = _asof(bt, ta)
            if k < 0 or ta - bt[k] > stale_ms:
                skipped["entry_stale"] += 1
                continue
        sig_ref = float(sig_bid[i]) if short else float(sig_ask[i])
        if usd_size:
            px0 = sig_ref if np.isfinite(sig_ref) and sig_ref > 0 else float(ep[k, 0])
            qsize = size / px0 if np.isfinite(px0) and px0 > 0 else 0.0
        else:
            qsize = size
        evwap, eq = walk(ep[k:k + 1], eqty[k:k + 1], qsize)
        evwap, eq = float(evwap[0]), float(eq[0])
        if eq <= 0 or (not cfg["partial_fills"] and eq < qsize - 1e-12):
            skipped["no_depth"] += 1
            continue
        entry_best = float(ep[k, 0])
        entry_px = evwap * (1 - xs) if short else evwap * (1 + xs)   # extra slippage worsens the fill
        ref = evwap if cfg["reference"] == "entry_fill" else sig_ref
        tpx = ref * (1 - tgt) if short else ref * (1 + tgt)
        spx = None if stop is None else (ref * (1 + stop) if short else ref * (1 - stop))
        t_fill = ta
        t_end = t_fill + te_ms
        j0 = np.searchsorted(bt, t_fill, side="right")
        j1 = np.searchsorted(bt, t_end, side="right")   # snapshots in (t_fill, t_end]
        if cfg["trigger"] == "vwap":
            if not usd_size and abs(eq - size) < 1e-12:
                if side not in full:
                    full[side] = walk(xp, xqty, size)
                trig, tfill = full[side][0][j0:j1], full[side][1][j0:j1]
            else:
                trig, tfill = walk(xp[j0:j1], xqty[j0:j1], eq)
            # cannot exit the full size at this snapshot -> no trigger
            trig = np.where(tfill + 1e-12 >= eq, trig, np.inf if short else -np.inf)
        else:
            trig = xp[j0:j1, 0]
        if short:
            hit_t = np.flatnonzero(trig < tpx)
            hit_s = np.flatnonzero(trig >= spx) if spx is not None else np.array([], int)
        else:
            hit_t = np.flatnonzero(trig > tpx)
            hit_s = np.flatnonzero(trig <= spx) if spx is not None else np.array([], int)
        if xmode == "limit" and lx > 0 and len(hit_t):
            # the take-profit limit is posted after the entry fill and only rests from t_fill + latency_exit
            hit_t = hit_t[bt[j0 + hit_t] >= t_fill + lx]
        ft = hit_t[0] if len(hit_t) else np.inf
        fs = hit_s[0] if len(hit_s) else np.inf
        if ft < fs:
            reason, t_evt = "target", int(bt[j0 + int(ft)])
        elif fs < ft:
            reason, t_evt = "stop", int(bt[j0 + int(fs)])
        else:
            reason, t_evt = "time", t_end
        exact = (xmode == "exact" and reason != "time") or (xmode == "limit" and reason == "target")
        tx = t_evt + (0 if exact else lx)
        kx = _asof(bt, tx)
        if exact:
            # resting bracket order: closes at exactly the barrier price at the trigger snapshot
            # (no exit latency, no book walk, no gap-through slippage; optimistic for stops)
            stale_exit = False
        elif kx < 0 or tx - bt[kx] > stale_ms:
            # stale book at exit arrival: fill at the next available snapshot (conservative delay), flagged
            kx = min(np.searchsorted(bt, tx, side="left"), n - 1)
            if bt[kx] >= part_end:
                skipped["no_exit_book"] += 1
                continue
            stale_exit = True
        else:
            stale_exit = False
        if exact:
            xvwap = exit_best = float(tpx if reason == "target" else spx)
            depth_short = False
        else:
            xvwap, xq = walk(xp[kx:kx + 1], xqty[kx:kx + 1], eq)
            xvwap = float(xvwap[0])
            if xq[0] + 1e-12 < eq:   # not enough visible depth: exit the remainder at the worst visible level (flag)
                worst = float(np.nanmax(xp[kx]) if short else np.nanmin(xp[kx]))
                xvwap = (xvwap * xq[0] + worst * (eq - xq[0])) / eq if xq[0] > 0 else worst
                depth_short = True
            else:
                depth_short = False
            exit_best = float(xp[kx, 0])
        xsx = 0.0 if exact else xs   # an exact-price exit has no extra slippage
        exit_px = xvwap * (1 + xsx) if short else xvwap * (1 - xsx)
        t_exit = max(int(bt[kx]), tx)
        gross_touch = (entry_best - exit_best) * eq * (-side)
        gross = (evwap - xvwap) * eq * (-side)
        extra = (evwap * xs + xvwap * xsx) * eq
        maker_exit = resting_tp and reason == "target"
        fees = (evwap * fee + xvwap * (maker_fee if maker_exit else fee)) * eq
        funding = 0.0
        if cfg.get("include_funding", True) and len(book["mk_t"]):
            h = (t_fill // HOUR_MS + 1) * HOUR_MS
            while h <= t_exit:
                km = _asof(book["mk_t"], h - 1)
                if km >= 0:   # positive rate: longs pay shorts
                    funding += float(book["mk_fund"][km]) * evwap * eq * (-side)
                h += HOUR_MS
        net = gross - extra - fees + funding
        notional = evwap * eq
        seg = gaps[j0:min(np.searchsorted(bt, t_exit, side="right"), n)]
        trades.append({
            "side": "short" if short else "long",
            "signal_t": t, "score": float(sig_score[i]), "signal_bid": float(sig_bid[i]), "signal_ask": float(sig_ask[i]),
            "entry_t": t_fill, "entry_px": entry_px,
            "entry_vwap": evwap, "entry_best": entry_best, "qty": eq, "partial": eq < qsize - 1e-12, "target_px": tpx,
            "stop_px": spx if spx is not None else np.nan, "exit_reason": reason, "trigger_t": t_evt, "exit_t": t_exit,
            "exit_px": exit_px, "exit_vwap": xvwap, "exit_best": exit_best, "hold_s": (t_exit - t_fill) / 1000,
            "gross_touch": gross_touch, "gross": gross, "impact": gross_touch - gross, "extra_slippage": extra, "fees": fees,
            "maker_exit": bool(maker_exit), "funding": funding, "net": net, "notional": notional, "ret_bps": net / notional * 1e4,
            "gross_bps": gross / notional * 1e4, "gap_exposed": bool(len(seg) and seg.max() > book["max_gap_ms"]),
            "stale_exit": stale_exit, "exit_depth_short": depth_short})
        last_exit = t_exit
        st["exits"] = [x for x in st["exits"] if x > t - 86_400_000] + [t_exit]
        last_entry = t
        open_until.append(t_exit)
    st["open_until"], st["last_exit"], st["last_entry"] = open_until, last_exit, last_entry
    return st


def finish(state: dict) -> dict:
    return {"trades": pd.DataFrame(state["trades"]), "skipped": state["skipped"], "candidates": state["candidates"]}


def run_partition(book_loader, sig_t, sig_score, sig_bid, cfgs: dict[str, tuple[float, dict]], part_start: int, part_end: int,
                  stale_ms: float, should_cancel=lambda: False, sig_side=None, sig_ask=None) -> dict:
    """Run several (threshold, cfg) variants over one partition, loading the book one UTC day at a time.

    book_loader(t0, t1) -> book dict. Signals of day d are processed with the book for
    [d - 10 min, d + 1 day + max exit horizon]; positions/cooldowns carry across days.
    """
    order = np.argsort(sig_t, kind="stable")
    sig_t, sig_score, sig_bid = sig_t[order], sig_score[order], sig_bid[order]
    sig_side = np.full(len(sig_t), -1, np.int8) if sig_side is None else np.asarray(sig_side)[order]
    sig_ask = sig_bid if sig_ask is None else np.asarray(sig_ask)[order]
    states = {k: new_state() for k in cfgs}
    if len(sig_t) == 0:
        return {k: finish(v) for k, v in states.items()}
    max_span = max(int(c["time_exit_s"] * 1000 + c["latency_entry_ms"] + c["latency_exit_ms"]) for _, c in cfgs.values())
    day = 86_400_000
    d = (int(sig_t[0]) // day) * day
    while d < part_end:
        if should_cancel():
            raise KeyboardInterrupt("cancelled")
        m = (sig_t >= d) & (sig_t < d + day)
        if m.any() and any((sig_score[m] >= thr).any() for thr, _ in cfgs.values()):
            book = book_loader(max(d - 600_000, part_start - 600_000), min(d + day + max_span + 120_000, part_end + 120_000))
            for k, (thr, c) in cfgs.items():
                run(book, sig_t[m], sig_score[m], sig_bid[m], thr, c, part_end, stale_ms, states[k], sig_side[m], sig_ask[m])
        d += day
    return {k: finish(v) for k, v in states.items()}


def summarize(df: pd.DataFrame, period_start: int, period_end: int) -> dict:
    span_days = max((period_end - period_start) / 86_400_000, 1e-9)
    out = {"trades": int(len(df)), "period_days": span_days}
    if len(df) == 0:
        out.update({k: 0.0 for k in ("gross", "net", "fees", "extra_slippage", "impact", "funding", "turnover")})
        out["note"] = "no trades"
        return out
    df = df.sort_values("exit_t")
    net = df["net"].to_numpy()
    eq = np.cumsum(net)
    peak = np.maximum.accumulate(np.r_[0, eq])[1:]
    dd = eq - peak
    wins, losses = net[net > 0].sum(), -net[net < 0].sum()
    streak = cur = 0
    for v in net:
        cur = cur + 1 if v < 0 else 0
        streak = max(streak, cur)
    daily = df.groupby(pd.to_datetime(df["exit_t"], unit="ms", utc=True).dt.floor("D"))["net"].sum()
    all_days = pd.date_range(pd.Timestamp(period_start, unit="ms", tz="UTC").floor("D"),
                             pd.Timestamp(period_end - 1, unit="ms", tz="UTC").floor("D"), freq="D")
    daily = daily.reindex(all_days, fill_value=0.0)
    exposure_ms = (df["exit_t"] - df["entry_t"]).clip(lower=0).sum()
    out.update({
        "gross_touch": float(df["gross_touch"].sum()), "gross": float(df["gross"].sum()), "impact": float(df["impact"].sum()),
        "extra_slippage": float(df["extra_slippage"].sum()), "fees": float(df["fees"].sum()), "funding": float(df["funding"].sum()),
        "maker_exits": int(df["maker_exit"].sum()) if "maker_exit" in df.columns else 0,
        "net": float(net.sum()), "turnover": float(2 * df["notional"].sum()),
        "win_rate": float((net > 0).mean()), "avg_ret_bps": float(df["ret_bps"].mean()), "median_ret_bps": float(df["ret_bps"].median()),
        "avg_gross_bps": float(df["gross_bps"].mean()),
        "profit_factor": float(wins / losses) if losses > 0 else None, "max_drawdown": float(dd.min()),
        "exposure_frac": float(exposure_ms / max(period_end - period_start, 1)), "avg_hold_s": float(df["hold_s"].mean()),
        "median_hold_s": float(df["hold_s"].median()), "longest_losing_streak": int(streak),
        "exit_reasons": df["exit_reason"].value_counts().to_dict(), "partial_fills": int(df["partial"].sum()),
        "gap_exposed": int(df["gap_exposed"].sum()), "stale_exits": int(df["stale_exit"].sum()),
        "trades_per_day": float(len(df) / span_days),
        "by_side": ({sd: {"trades": int((df["side"] == sd).sum()), "net": float(df.loc[df["side"] == sd, "net"].sum()),
                          "gross": float(df.loc[df["side"] == sd, "gross"].sum()),
                          "avg_ret_bps": float(df.loc[df["side"] == sd, "ret_bps"].mean()) if (df["side"] == sd).any() else None,
                          "win_rate": float((df.loc[df["side"] == sd, "net"] > 0).mean()) if (df["side"] == sd).any() else None}
                     for sd in ("short", "long")} if "side" in df.columns else None),
        "daily_sharpe_ann": float(daily.mean() / daily.std() * np.sqrt(365)) if len(daily) > 2 and daily.std() > 0 else None,
        "per_trade_sharpe": float(df["ret_bps"].mean() / df["ret_bps"].std()) if len(df) > 2 and df["ret_bps"].std() > 0 else None,
        "sharpe_note": "daily_sharpe_ann = mean/std of calendar-day net PnL (days without trades = 0) x sqrt(365) (24/7 market); "
                       "few days -> very noisy", "n_days_for_sharpe": int(len(daily))})
    return out


def equity_curve(df: pd.DataFrame) -> dict:
    if len(df) == 0:
        return {"t": [], "equity": [], "drawdown": []}
    df = df.sort_values("exit_t")
    eq = np.cumsum(df["net"].to_numpy())
    peak = np.maximum.accumulate(np.r_[0, eq])[1:]
    return {"t": df["exit_t"].astype(np.int64).tolist(), "equity": eq.tolist(), "drawdown": (eq - peak).tolist(),
            "gross": np.cumsum(df["gross"].to_numpy()).tolist()}
