import numpy as np
import pytest

from hftlab import backtest as BT


def book(ts, bids, asks, depth=100.0, levels=3, tick=0.1):
    """Synthetic books: best prices per snapshot, `levels` levels each with `depth` qty."""
    n = len(ts)
    bp = np.full((n, 20), np.nan)
    ap = np.full((n, 20), np.nan)
    bq = np.zeros((n, 20))
    aq = np.zeros((n, 20))
    for i in range(n):
        for lv in range(levels):
            bp[i, lv] = bids[i] - tick * lv
            ap[i, lv] = asks[i] + tick * lv
            bq[i, lv] = depth
            aq[i, lv] = depth
    return {"t": np.asarray(ts, np.int64), "bp": bp, "bq": bq, "ap": ap, "aq": aq,
            "mk_t": np.array([], np.int64), "mk_fund": np.array([]), "max_gap_ms": 60_000}


def cfg(**kw):
    c = {"size": 1.0, "target_bps": 10.0, "stop_mult": 1.0, "time_exit_s": 60, "latency_entry_ms": 0, "latency_exit_ms": 0,
         "fees": {"taker_bps": 0.0}, "extra_slippage_bps": 0.0, "reference": "entry_fill", "trigger": "touch", "partial_fills": True,
         "max_positions": 1, "cooldown_s": 0, "include_funding": False}
    c.update(kw)
    return c


def run1(b, c, sig_t=(0,), part_end=10**9):
    st = BT.run(b, np.array(sig_t, np.int64), np.ones(len(sig_t)), b["bp"][np.searchsorted(b["t"], sig_t), 0], 0.5, c, part_end)
    return BT.finish(st)


def test_short_target_accounting():
    ts = [0, 1000, 2000, 3000]
    b = book(ts, [10000, 10000, 9985, 9985], [10000.1, 10000.1, 9988.0, 9985.1])
    r = run1(b, cfg())
    tr = r["trades"].iloc[0]
    assert tr.exit_reason == "target"                      # 9988 < 10000*(1-10bps)=9990
    assert tr.entry_vwap == pytest.approx(10000.0)         # sold at the bid
    assert tr.exit_vwap == pytest.approx(9988.0)           # bought back at the ask
    assert tr.gross == pytest.approx(12.0) and tr.net == pytest.approx(12.0)


def test_stop_uses_ask_side():
    # bid stays flat, ask rises above stop -> stop on the executable buy side
    ts = [0, 1000, 2000]
    b = book(ts, [10000, 10000, 10000], [10000.1, 10011.0, 10011.0])
    tr = run1(b, cfg())["trades"].iloc[0]
    assert tr.exit_reason == "stop" and tr.exit_vwap == pytest.approx(10011.0)
    assert tr.gross == pytest.approx(-11.0)


def test_time_exit():
    ts = list(range(0, 120_001, 1000))
    b = book(ts, [10000] * len(ts), [10000.1] * len(ts))
    tr = run1(b, cfg(time_exit_s=30))["trades"].iloc[0]
    assert tr.exit_reason == "time" and tr.hold_s == pytest.approx(30.0)
    assert tr.gross == pytest.approx(-0.1)


def test_fees_and_extra_slippage_both_legs():
    ts = list(range(0, 120_001, 1000))
    b = book(ts, [10000] * len(ts), [10000.1] * len(ts))
    tr = run1(b, cfg(time_exit_s=30, fees={"taker_bps": 1.0}, extra_slippage_bps=2.0))["trades"].iloc[0]
    assert tr.fees == pytest.approx((10000 + 10000.1) * 1e-4)
    assert tr.extra_slippage == pytest.approx((10000 + 10000.1) * 2e-4)
    assert tr.net == pytest.approx(tr.gross - tr.fees - tr.extra_slippage)


def test_depth_walk_impact_and_partial():
    ts = list(range(0, 120_001, 1000))
    b = book(ts, [10000] * len(ts), [10000.1] * len(ts), depth=1.0, levels=3)
    tr = run1(b, cfg(size=2.0, time_exit_s=10))["trades"].iloc[0]
    assert tr.entry_vwap == pytest.approx((10000 + 9999.9) / 2)    # walked 2 levels
    assert tr.impact > 0 and not tr.partial
    tr = run1(b, cfg(size=5.0, time_exit_s=10))["trades"].iloc[0]
    assert tr.partial and tr.qty == pytest.approx(3.0)              # only 3 visible
    r = run1(b, cfg(size=5.0, time_exit_s=10, partial_fills=False))
    assert len(r["trades"]) == 0 and r["skipped"]["no_depth"] == 1


def test_latency_entry_uses_later_book():
    ts = [0, 400, 1000, 2000, 70_000]
    b = book(ts, [10000, 9990, 9990, 9990, 9990], [10000.1, 9990.1, 9990.1, 9990.1, 9990.1])
    tr = run1(b, cfg(latency_entry_ms=500, time_exit_s=30))["trades"].iloc[0]
    assert tr.entry_vwap == pytest.approx(9990.0)


def test_one_position_and_cooldown_and_boundary():
    ts = list(range(0, 300_001, 1000))
    b = book(ts, [10000] * len(ts), [10000.1] * len(ts))
    r = run1(b, cfg(time_exit_s=30), sig_t=(0, 10_000, 40_000))
    assert len(r["trades"]) == 2 and r["skipped"]["position_limit"] == 1
    r = run1(b, cfg(time_exit_s=30, cooldown_s=20), sig_t=(0, 40_000, 60_000))
    assert len(r["trades"]) == 2 and r["skipped"]["cooldown"] == 1
    r = run1(b, cfg(time_exit_s=30), sig_t=(0,), part_end=20_000)
    assert len(r["trades"]) == 0 and r["skipped"]["boundary_skip"] == 1


def test_vwap_trigger_is_more_conservative_than_touch():
    ts = [0, 1000, 2000, 70_000]
    # best ask hits target but with tiny size; full size cover would be above target
    b = book(ts, [10000] * 4, [10000.1, 9989.0, 10000.1, 10000.1], depth=1.0, levels=3)
    b["aq"][1, 0] = 0.1
    b["ap"][1, 1:3] = [9995.0, 9996.0]
    t_touch = run1(b, cfg(trigger="touch"))["trades"].iloc[0]
    t_vwap = run1(b, cfg(trigger="vwap"))["trades"].iloc[0]
    assert t_touch.exit_reason == "target" and t_vwap.exit_reason != "target"


def test_summary_metrics():
    import pandas as pd
    df = pd.DataFrame({"exit_t": [1, 2, 3, 4], "entry_t": [0, 1, 2, 3], "net": [1.0, -2.0, -1.0, 3.0], "gross": [1, -2, -1, 3.0],
                       "gross_touch": [1, -2, -1, 3.0], "impact": [0] * 4, "extra_slippage": [0] * 4, "fees": [0] * 4, "funding": [0] * 4,
                       "notional": [100] * 4, "ret_bps": [100, -200, -100, 300.0], "gross_bps": [0] * 4, "hold_s": [1] * 4,
                       "exit_reason": ["target"] * 4, "partial": [False] * 4, "gap_exposed": [False] * 4, "stale_exit": [False] * 4})
    s = BT.summarize(df, 0, 86_400_000)
    assert s["net"] == 1.0 and s["win_rate"] == 0.5 and s["max_drawdown"] == -3.0
    assert s["longest_losing_streak"] == 2 and s["profit_factor"] == pytest.approx(4 / 3)


def run_side(b, c, side, sig_t=(0,), part_end=10**9):
    k = np.searchsorted(b["t"], sig_t)
    st = BT.run(b, np.array(sig_t, np.int64), np.ones(len(sig_t)), b["bp"][k, 0], 0.5, c, part_end,
                sig_side=np.full(len(sig_t), side), sig_ask=b["ap"][k, 0])
    return BT.finish(st)


def test_long_target_accounting():
    ts = [0, 1000, 2000, 3000]
    b = book(ts, [10000, 10000, 10012.0, 10015], [10000.1, 10000.1, 10012.1, 10015.1])
    tr = run_side(b, cfg(), +1)["trades"].iloc[0]
    assert tr.side == "long" and tr.exit_reason == "target"     # bid 10012 > 10000.1*(1+10bps)=10010.1
    assert tr.entry_vwap == pytest.approx(10000.1)               # bought at the ask
    assert tr.exit_vwap == pytest.approx(10012.0)                # sold at the bid
    assert tr.gross == pytest.approx(11.9)


def test_long_stop_uses_bid_side():
    ts = [0, 1000, 2000]
    b = book(ts, [10000, 9989.0, 9989.0], [10000.1, 10000.1, 10000.1])   # ask flat, bid falls
    tr = run_side(b, cfg(), +1)["trades"].iloc[0]
    assert tr.exit_reason == "stop" and tr.exit_vwap == pytest.approx(9989.0)
    assert tr.gross == pytest.approx(9989.0 - 10000.1)


def test_long_time_exit_and_fees():
    ts = list(range(0, 120_001, 1000))
    b = book(ts, [10000] * len(ts), [10000.1] * len(ts))
    tr = run_side(b, cfg(time_exit_s=30, fees={"taker_bps": 1.0}), +1)["trades"].iloc[0]
    assert tr.exit_reason == "time" and tr.gross == pytest.approx(-0.1)     # pays the spread like a short
    assert tr.fees == pytest.approx((10000.1 + 10000) * 1e-4)


def test_funding_sign_long_vs_short():
    ts = list(range(0, 4_000_000, 10_000))
    b = book(ts, [10000] * len(ts), [10000.1] * len(ts))
    b["mk_t"] = np.array([0], np.int64)
    b["mk_fund"] = np.array([0.0001])
    c = cfg(time_exit_s=3_700, include_funding=True)
    short = run_side(b, c, -1)["trades"].iloc[0]
    long = run_side(b, c, +1)["trades"].iloc[0]
    assert short.funding > 0 and long.funding < 0                # positive rate: longs pay shorts


def test_shared_position_limit_across_sides():
    ts = list(range(0, 300_001, 1000))
    b = book(ts, [10000] * len(ts), [10000.1] * len(ts))
    st = BT.run(b, np.array([0, 10_000], np.int64), np.ones(2), b["bp"][[0, 10], 0], 0.5, cfg(time_exit_s=30), 10**9,
                sig_side=np.array([-1, 1]), sig_ask=b["ap"][[0, 10], 0])
    r = BT.finish(st)
    assert len(r["trades"]) == 1 and r["skipped"]["position_limit"] == 1


def test_usd_notional_size():
    # $1000 at a 10000 bid -> 0.1 contracts; notional ~ $1000 and PnL scales with it
    ts = [0, 1000, 2000, 3000]
    b = book(ts, [10000, 10000, 9985, 9985], [10000.1, 10000.1, 9988.0, 9985.1])
    r1 = run1(b, cfg())["trades"].iloc[0]
    r = run1(b, cfg(size=1000.0, size_unit="usd"))["trades"].iloc[0]
    assert r["qty"] == pytest.approx(0.1)
    assert r["notional"] == pytest.approx(1000.0, rel=1e-6)
    assert not r["partial"]
    assert r["net"] == pytest.approx(r1["net"] * 0.1, rel=1e-9)
    assert r["ret_bps"] == pytest.approx(r1["ret_bps"], rel=1e-9)


def test_usd_size_config_validation():
    from hftlab.config import BacktestConfig
    assert BacktestConfig(size=1000, size_unit="usd").size == 1000
    assert BacktestConfig().size_unit == "contracts"
    with pytest.raises(Exception):
        BacktestConfig(size=50000, size_unit="contracts")


def test_max_positions_not_blocked_by_open_trade_exit():
    # regression: with max_positions > 1 and cooldown 0, a second signal while the first trade is open must enter
    ts = np.arange(0, 120_001, 1000)
    b = book(ts, np.full(len(ts), 10000.0), np.full(len(ts), 10000.1))
    r = run1(b, cfg(time_exit_s=30, max_positions=2), sig_t=(0, 5_000, 10_000))
    assert len(r["trades"]) == 2 and r["skipped"]["position_limit"] == 1 and r["skipped"]["cooldown"] == 0


def test_exact_exit_fill_closes_at_barrier_price():
    # short: ask jumps through target (9988 < 9990) and through stop (10011 > 10010): exact mode books the barrier
    ts = [0, 1000, 2000, 3000]
    b = book(ts, [10000, 10000, 9985, 9985], [10000.1, 10000.1, 9988.0, 9985.1])
    tr = run1(b, cfg(exit_fill="exact", latency_exit_ms=500, extra_slippage_bps=1.0))["trades"].iloc[0]
    assert tr.exit_reason == "target" and tr.exit_vwap == pytest.approx(9990.0) and tr.exit_px == pytest.approx(9990.0)
    assert tr.exit_t == tr.trigger_t == 2000
    b = book(ts[:3], [10000] * 3, [10000.1, 10011.0, 10011.0])
    tr = run1(b, cfg(exit_fill="exact"))["trades"].iloc[0]
    assert tr.exit_reason == "stop" and tr.exit_vwap == pytest.approx(10010.0) and tr.gross == pytest.approx(-10.0)
    # long mirrors it
    b = book(ts, [10000, 10000, 10012.0, 10015], [10000.1, 10000.1, 10012.1, 10015.1])
    tr = run_side(b, cfg(exit_fill="exact"), +1)["trades"].iloc[0]
    assert tr.exit_reason == "target" and tr.exit_vwap == pytest.approx(10000.1 * 1.001)
    # time exits are still market fills
    ts = list(range(0, 120_001, 1000))
    b = book(ts, [10000] * len(ts), [10000.1] * len(ts))
    tr = run1(b, cfg(time_exit_s=30, exit_fill="exact"))["trades"].iloc[0]
    assert tr.exit_reason == "time" and tr.exit_vwap == pytest.approx(10000.1)


def test_entry_book_next_never_fills_on_the_signal_snapshot():
    # snapshot at 0 (stale), the signal at 3000 sees it; price jumps at the next snapshot (5400)
    ts = [0, 5400, 10_000, 70_000]
    b = book(ts, [10000, 10010, 10010, 10010], [10000.1, 10010.1, 10010.1, 10010.1])
    sig = np.array([3000], np.int64)
    run = lambda c: BT.finish(BT.run(b, sig, np.ones(1), np.array([10000.0]), 0.5, c, 10**9, sig_side=np.ones(1, np.int8),
                                     sig_ask=np.array([10000.1])))["trades"].iloc[0]
    old = run(cfg(latency_entry_ms=500, time_exit_s=30, entry_book="asof"))
    new = run(cfg(latency_entry_ms=500, time_exit_s=30, entry_book="next"))
    assert old.entry_vwap == pytest.approx(10000.1) and old.entry_t == 3500        # leaky: stale snapshot at 0
    assert new.entry_vwap == pytest.approx(10010.1) and new.entry_t == 5400        # first snapshot after arrival
    # latency longer than the snapshot gap: still the first snapshot at/after arrival
    late = run(cfg(latency_entry_ms=3000, time_exit_s=30, entry_book="next"))
    assert late.entry_t == 10_000


def test_entry_book_next_skips_when_no_fresh_snapshot():
    b = book([0, 50_000, 200_000], [10000] * 3, [10000.1] * 3)
    st = BT.run(b, np.array([1000], np.int64), np.ones(1), np.array([10000.0]), 0.5,
                cfg(entry_book="next", latency_entry_ms=500), 10**9, stale_ms=30_000)
    assert len(st["trades"]) == 0 and st["skipped"]["entry_stale"] == 1


def test_old_configs_default_to_asof_entry_book():
    from hftlab import config as C
    d = C.ExperimentConfig(dataset=C.DatasetConfig(start="2030-01-01", end="2030-01-05")).model_dump()
    assert d["backtest"]["entry_book"] == "next"
    del d["backtest"]["entry_book"]
    assert C.stored_experiment_config(d).backtest.entry_book == "asof"


def test_limit_exit_maker_fee_on_target_taker_on_stop_and_time():
    # short, target 10 bps from 10000 = 9990; ask trades through (9988) at 2000 -> limit fills at 9990 with maker fee
    ts = [0, 1000, 2000, 3000]
    b = book(ts, [10000, 10000, 9985, 9985], [10000.1, 10000.1, 9988.0, 9985.1])
    c = cfg(exit_fill="limit", latency_exit_ms=500, extra_slippage_bps=1.0, fees={"taker_bps": 4.5, "maker_bps": 1.5})
    tr = run1(b, c)["trades"].iloc[0]
    assert tr.exit_reason == "target" and tr.maker_exit
    assert tr.exit_vwap == pytest.approx(9990.0) and tr.exit_t == tr.trigger_t == 2000     # no exit latency, no slippage
    assert tr.fees == pytest.approx(10000 * 4.5e-4 + 9990 * 1.5e-4)
    assert tr.extra_slippage == pytest.approx(10000 * 1e-4)                               # entry leg only
    # market mode: same trade pays taker on both legs and fills after latency at the ask
    m = run1(b, {**c, "exit_fill": "market"})["trades"].iloc[0]
    assert not m.maker_exit and m.fees == pytest.approx((m.entry_vwap + m.exit_vwap) * 4.5e-4)
    # stop: market order, taker fee, walks the ask after latency
    b = book(ts[:3], [10000] * 3, [10000.1, 10011.0, 10011.0])
    tr = run1(b, cfg(exit_fill="limit", fees={"taker_bps": 4.5, "maker_bps": 1.5}))["trades"].iloc[0]
    assert tr.exit_reason == "stop" and not tr.maker_exit and tr.exit_vwap == pytest.approx(10011.0)
    assert tr.fees == pytest.approx((10000 + 10011.0) * 4.5e-4)
    # time exit: taker
    ts = list(range(0, 120_001, 1000))
    b = book(ts, [10000] * len(ts), [10000.1] * len(ts))
    tr = run1(b, cfg(time_exit_s=30, exit_fill="limit", fees={"taker_bps": 4.5, "maker_bps": 1.5}))["trades"].iloc[0]
    assert tr.exit_reason == "time" and not tr.maker_exit and tr.fees == pytest.approx((10000 + 10000.1) * 4.5e-4)


def test_limit_exit_rests_only_after_latency_and_needs_trade_through():
    # through-target snapshot at 1000 is before the limit is live (fill 0 + latency 1500) -> not a fill; next one at 2000 is
    ts = [0, 1000, 2000, 3000]
    b = book(ts, [10000, 9985, 9985, 9985], [10000.1, 9988.0, 9988.0, 9988.0])
    tr = run1(b, cfg(exit_fill="limit", latency_exit_ms=1500))["trades"].iloc[0]
    assert tr.exit_reason == "target" and tr.trigger_t == 2000
    # touching the target exactly is not a fill (strict inequality = queue haircut)
    ts = list(range(0, 120_001, 1000))
    asks = [10000.1] + [9990.0] * (len(ts) - 1)
    b = book(ts, [10000] * len(ts), asks)
    tr = run1(b, cfg(time_exit_s=30, exit_fill="limit"))["trades"].iloc[0]
    assert tr.exit_reason == "time"
    # long mirrors it: target above, maker fee
    ts = [0, 1000, 2000, 3000]
    b = book(ts, [10000, 10000, 10012.0, 10015], [10000.1, 10000.1, 10012.1, 10015.1])
    tr = run_side(b, cfg(exit_fill="limit", fees={"taker_bps": 4.5, "maker_bps": 1.5}), +1)["trades"].iloc[0]
    assert tr.exit_reason == "target" and tr.maker_exit and tr.exit_vwap == pytest.approx(10000.1 * 1.001)


def test_maker_bps_missing_means_taker_everywhere():
    ts = [0, 1000, 2000, 3000]
    b = book(ts, [10000, 10000, 9985, 9985], [10000.1, 10000.1, 9988.0, 9985.1])
    tr = run1(b, cfg(exit_fill="exact", fees={"taker_bps": 2.0}))["trades"].iloc[0]
    assert tr.fees == pytest.approx((10000 + 9990) * 2e-4)
