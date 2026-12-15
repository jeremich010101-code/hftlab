"""Configuration schemas, option lists, paths and code/schema versions.

Every non-obvious assumption lives here as an explicit, documented setting (see README "Assumptions").
All distances are basis points (bps) unless a name says otherwise. All times are UTC.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# ---------------------------------------------------------------- versions (bump to invalidate caches)
MARKET_VERSION = "m2"      # cleaned snapshot tables
FEATURE_VERSION = "f2"     # causal tabular features
LABEL_VERSION = "l1"       # forward min-ask windows (bracket labels are computed on load from the market cache)
SEQ_VERSION = "s2"         # sequence base channels

# ---------------------------------------------------------------- paths
ROOT = Path(os.environ.get("HFTLAB_ROOT", Path(__file__).resolve().parent.parent))
RAW_DIR = Path(os.environ.get("HFTLAB_RAW_DIR", ROOT / "data" / "cryptohftdata" / "daily")).resolve()
WORK_DIR = Path(os.environ.get("HFTLAB_WORK_DIR", ROOT / "lab")).resolve()
PREP_DIR = WORK_DIR / "prepared"
RUNS_DIR = WORK_DIR / "runs"
LOG_DIR = WORK_DIR / "logs"
DB_PATH = WORK_DIR / "hftlab.sqlite"
HL_DIR = Path(os.environ.get("HFTLAB_HL_DIR", ROOT / "data" / "cryptohftdata" / "hl")).resolve()

# ---------------------------------------------------------------- instruments
# Each instrument has its own raw directory (same cryptohftdata layout) and its own cleaned-market cache.
# The default instrument keeps the original cache paths and cache keys, so datasets prepared before
# instruments existed stay valid. fee_bps / maker_fee_bps = default taker / maker fee per side used when a config does not set one.
DEFAULT_INSTRUMENT = "xyz:SP500"
INSTRUMENT = DEFAULT_INSTRUMENT   # legacy name
INSTRUMENTS = {
    "xyz:SP500": {"raw_dir": None, "fee_bps": 0.9, "maker_fee_bps": 0.3, "label": "xyz:SP500 (HIP-3 S&P 500 perp)",
                  "fee_note": "HIP-3 growth mode: all-in taker 0.45-0.9 bps (live meta 2026-11-03); maker ~0.15-0.3 bps "
                              "(derived from the docs' HIP-3 formula: 1.5 bps x 0.1 growth x 1-2 deployer factor, 2026-11-10)"},
    "BTC": {"raw_dir": "BTC", "fee_bps": 4.5, "maker_fee_bps": 1.5, "label": "BTC (Hyperliquid perp)",
            "fee_note": "Hyperliquid base perp tier-0 taker 4.5 / maker 1.5 bps (docs, retrieved 2026-11-10); lower with volume tier / staking",
            "book_note": "raw book thinned to <= 1 snapshot / 5 s at download (experiments/download_hl_crypto.py)"},
    "SOL": {"raw_dir": "SOL", "fee_bps": 4.5, "maker_fee_bps": 1.5, "label": "SOL (Hyperliquid perp)",
            "fee_note": "Hyperliquid base perp tier-0 taker 4.5 / maker 1.5 bps (docs, retrieved 2026-11-10); lower with volume tier / staking",
            "book_note": "raw book thinned to <= 1 snapshot / 5 s at download (experiments/download_hl_crypto.py)"},
    "ETH": {"raw_dir": "ETH", "fee_bps": 4.5, "maker_fee_bps": 1.5, "label": "ETH (Hyperliquid perp)",
            "fee_note": "Hyperliquid base perp tier-0 taker 4.5 / maker 1.5 bps (docs, retrieved 2026-11-10); lower with volume tier / staking",
            "book_note": "raw book thinned to <= 1 snapshot / 5 s at download (experiments/download_hl_crypto.py)"},
}


def raw_dir_for(inst: str) -> Path:
    """Raw directory of an instrument. The default instrument reads RAW_DIR at call time (tests patch it)."""
    if inst not in INSTRUMENTS:
        raise ValueError(f"unknown instrument {inst!r}; allowed {list(INSTRUMENTS)}")
    r = INSTRUMENTS[inst]["raw_dir"]
    if r is None:
        return RAW_DIR
    return Path(r) if Path(r).is_absolute() else HL_DIR / r


def inst_suffix(inst: str) -> str:
    """'' for the default instrument (original paths), '_<SYM>' otherwise; safe for file-system names."""
    return "" if inst == DEFAULT_INSTRUMENT else "_" + "".join(ch if ch.isalnum() else "-" for ch in inst)

# ---------------------------------------------------------------- UI option lists
TARGET_BPS_OPTIONS = [5, 8, 10, 12, 15, 18, 20, 23, 25, 30]   # presets (UI suggestions, prevalence table); any value in (0, TARGET_BPS_MAX] is allowed
TARGET_BPS_MAX = 500.0
HORIZON_S_OPTIONS = [10, 20, 30, 60, 120, 180, 300, 450, 600, 900, 1200]
LOOKBACK_S_OPTIONS = [10, 20, 30, 60, 120, 180, 300, 450, 600, 900, 1200]
STOP_MULT_OPTIONS = [0.5, 0.75, 1.0, 1.25, 1.5]
TIME_EXIT_PRESETS_S = [10, 30, 60, 120, 300, 600, 900, 1800]
SAMPLE_STEP_OPTIONS_S = [1, 2, 5, 10, 30, 60]
ROLLING_WINDOWS_S = [10, 30, 60, 120, 300, 600, 900, 1200]
MODEL_TYPES = ["xgboost", "lightgbm", "random_forest", "svc", "mlp", "lstm", "gru", "resnet", "attention",
               "logreg", "dummy"]
SEQUENCE_MODELS = {"lstm", "gru", "resnet", "attention"}
TORCH_MODELS = SEQUENCE_MODELS | {"mlp"}
FEATURE_GROUPS = {
    "book": "Best bid/ask, spread (bps), relative spread, microprice offset, snapshot age",
    "depth": "Depth, order-book imbalance and depth ratio at several levels, depth shape/slope",
    "returns": "Causal mid log-returns and realized volatility over past windows",
    "rise": "Original-repo rise ratio: ask1 change over past windows (causal)",
    "intensity": "Book-update intensity and quote-change counts over past windows",
    "quote_ofi": "L1 order-flow imbalance from QUOTE changes (Cont-Kukanov-Stoikov); not trade flow",
    "deep_book": "Deep-book dynamics for levels 1-5 and 6-N over past windows: multi-level order-flow imbalance, liquidity churn (added+pulled), change of resting bid/ask depth and of band imbalance",
    "trades": "Trade flow from the recorded trade stream: signed/buy/sell volume, counts, imbalance, VWAP gap, size, last-trade gap, trade return",
    "mark": "Mark/oracle feed: funding rate and its change, mark-index basis and its change, mark and oracle-index returns, book-mid vs oracle gap",
    "oi": "Open interest: log change over past windows, z-score vs past window, OI change per unit of price move",
    "time": "Time of day (sin/cos), weekday, US cash-session flag",
    "orderflow": "Trade-only order flow: rolling + session + previous-session volume profile (POC / value area / HVN / LVN distances), footprint diagonal imbalances and stacks, session cumulative delta, price/CVD divergence",
}

# Order-flow (footprint / volume profile) price bins per instrument, in bps of price (log-spaced, see orderflow.py).
# fp = footprint bins (fine, ~2-5 ticks); vp = volume-profile bins (coarser so a 5-20 min profile has ~10+ bins).
ORDERFLOW_DEFAULT = {"fp_bin_bps": 0.5, "vp_bin_bps": 2.0, "imb_ratio": 3.0, "va_frac": 0.70, "hvn_k": 1.5, "lvn_k": 0.5}
ORDERFLOW_BY_INSTRUMENT = {"xyz:SP500": {"fp_bin_bps": 0.25, "vp_bin_bps": 0.5}}


def orderflow_params(inst: str, overrides: Optional[dict] = None) -> dict:
    """Instrument defaults, then any non-null user overrides (DatasetConfig.orderflow)."""
    return ORDERFLOW_DEFAULT | ORDERFLOW_BY_INSTRUMENT.get(inst, {}) | {k: v for k, v in (overrides or {}).items() if v is not None}


def stable_hash(obj, n: int = 12) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:n]


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------- dataset
class QualityConfig(_Base):
    """Data-quality rules. A label window is invalid when it contains a gap in VALID book
    observations longer than `max_gap_s`, or when it runs past the end of the loaded data."""
    max_gap_s: float = Field(30.0, gt=0, le=600, description="Largest tolerated gap between valid book snapshots inside a label window / before a decision (s)")
    stale_s: float = Field(30.0, gt=0, le=600, description="A decision is invalid if the latest valid book is older than this (s)")
    history_gap_s: float = Field(300.0, gt=0, le=7200, description="Rolling features need continuous history: a decision needs `lookback` seconds since the last snapshot gap longer than this (s)")
    drop_locked: bool = Field(False, description="Treat locked books (bid == ask) as invalid. Crossed books are always invalid.")


class OrderflowConfig(_Base):
    """Overrides for the orderflow feature group (null = instrument default, config.ORDERFLOW_*)."""
    fp_bin_bps: Optional[float] = Field(None, ge=0.05, le=50, description="Footprint price-bin size (bps of price, log-spaced)")
    vp_bin_bps: Optional[float] = Field(None, ge=0.05, le=100, description="Volume-profile price-bin size (bps of price, log-spaced)")
    imb_ratio: Optional[float] = Field(None, ge=1.1, le=20, description="Footprint diagonal-imbalance ratio (ask[p] >= ratio x bid[p-1])")
    va_frac: Optional[float] = Field(None, ge=0.3, le=0.95, description="Value-area volume fraction")
    hvn_k: Optional[float] = Field(None, ge=1.0, le=10, description="HVN: smoothed local max >= hvn_k x mean bin volume")
    lvn_k: Optional[float] = Field(None, gt=0, le=1.0, description="LVN: smoothed local min <= lvn_k x mean bin volume")


class DatasetConfig(_Base):
    instrument: str = Field(DEFAULT_INSTRUMENT, description="Instrument whose raw data is used (see INSTRUMENTS)")
    start: str = Field(..., description="Start datetime, ISO-8601, interpreted as UTC")
    end: str = Field(..., description="End datetime (exclusive), ISO-8601, UTC")
    clock: Literal["received", "exchange"] = Field(
        "received", description="Timeline: collector receive time (what was knowable, default) or exchange event time")
    sampling: Literal["grid", "snapshot"] = Field(
        "grid", description="grid = decision every `sample_step_s` using the last book; snapshot = decision at every book snapshot")
    sample_step_s: int = Field(5, description="Decision grid step (s) when sampling = grid")
    depth_levels: int = Field(10, ge=1, le=20, description="Order-book levels used by depth features")
    feature_groups: list[str] = Field(default_factory=lambda: list(FEATURE_GROUPS))
    lookback_s: int = Field(1200, description="Longest past window available to features (s); experiments may use a shorter look-back")
    horizons_s: list[int] = Field(default_factory=lambda: list(HORIZON_S_OPTIONS))
    quality: QualityConfig = Field(default_factory=QualityConfig)
    seq_resolution_s: int = Field(5, ge=1, le=60, description="Resolution of the sequence base grid (s)")
    orderflow: Optional[OrderflowConfig] = Field(None, description="orderflow feature-group parameters (null = instrument defaults)")

    @field_validator("instrument")
    @classmethod
    def _inst(cls, v):
        if v not in INSTRUMENTS:
            raise ValueError(f"instrument must be one of {list(INSTRUMENTS)}")
        return v

    @field_validator("sample_step_s")
    @classmethod
    def _step(cls, v):
        if v not in SAMPLE_STEP_OPTIONS_S:
            raise ValueError(f"sample_step_s must be one of {SAMPLE_STEP_OPTIONS_S}")
        return v

    @field_validator("feature_groups", mode="before")
    @classmethod
    def _legacy_groups(cls, v):
        if isinstance(v, list) and "context" in v:      # pre-f2 presets: 'context' was split into mark + time
            v = [g for g in v if g != "context"] + ["mark", "time"]
        return v

    @field_validator("feature_groups")
    @classmethod
    def _groups(cls, v):
        bad = set(v) - set(FEATURE_GROUPS)
        if bad or not v:
            raise ValueError(f"unknown/empty feature groups {sorted(bad)}; allowed {list(FEATURE_GROUPS)}")
        return sorted(set(v), key=list(FEATURE_GROUPS).index)

    @field_validator("lookback_s")
    @classmethod
    def _lb(cls, v):
        if v not in LOOKBACK_S_OPTIONS:
            raise ValueError(f"lookback_s must be one of {LOOKBACK_S_OPTIONS}")
        return v

    @field_validator("horizons_s")
    @classmethod
    def _hz(cls, v):
        bad = set(v) - set(HORIZON_S_OPTIONS)
        if bad or not v:
            raise ValueError(f"horizons must be from {HORIZON_S_OPTIONS}")
        return sorted(set(v))

    @model_validator(mode="after")
    def _range(self):
        import pandas as pd
        s, e = pd.Timestamp(self.start, tz="UTC") if pd.Timestamp(self.start).tzinfo is None else pd.Timestamp(self.start), \
            pd.Timestamp(self.end, tz="UTC") if pd.Timestamp(self.end).tzinfo is None else pd.Timestamp(self.end)
        if e <= s:
            raise ValueError("end must be after start")
        # orderflow params only matter with the orderflow group; all-null = defaults. Normalised to None so
        # dataset ids / caches equal those of configs without the block.
        of = self.orderflow
        if of is not None and ("orderflow" not in self.feature_groups or all(v is None for v in of.model_dump().values())):
            self.orderflow = None
        return self

    def orderflow_params(self) -> dict:
        return orderflow_params(self.instrument, self.orderflow.model_dump() if self.orderflow else None)

    def inst_key(self) -> dict:
        """Cache-key part for the instrument; empty for the default so pre-instrument keys are unchanged."""
        return {} if self.instrument == DEFAULT_INSTRUMENT else {"inst": self.instrument}

    def feature_key(self) -> dict:
        return {"v": FEATURE_VERSION, "clock": self.clock, "sampling": self.sampling, "step": self.sample_step_s,
                "depth": self.depth_levels, "groups": self.feature_groups, "lookback": self.lookback_s,
                "q": self.quality.model_dump()} | self.inst_key() | (
            {"of": self.orderflow_params()} if "orderflow" in self.feature_groups else {})

    def dataset_id(self) -> str:
        d = self.model_dump()
        if d["instrument"] == DEFAULT_INSTRUMENT:
            d.pop("instrument")
        if d["orderflow"] is None:
            d.pop("orderflow")          # ids of configs without overrides are unchanged
        else:
            d["orderflow"] = {k: v for k, v in d["orderflow"].items() if v is not None}
        return "ds_" + stable_hash(d)


# ---------------------------------------------------------------- label
class LabelConfig(_Base):
    """kind = bracket (default): the label is the bracket trade the backtest takes. For a short at t:
    y_t = 1 iff the best ask goes below b_t(1 - d/1e4) inside (t, t+H] BEFORE it reaches b_t(1 + k d/1e4)
    (k = stop_mult; no stop -> identical to touch). Long mirrors it on the bid from a_t.
    kind = touch (legacy, runs before 2026-11-05): fall y_t = 1 if min(best ask in (t, t+H]) < b_t(1 - d/1e4);
    rise y_t = 1 if max(best bid in (t, t+H]) > a_t(1 + d/1e4). Touch ignores the stop, so a whipsaw that hits
    the stop first still counts as a win, and it mostly measures volatility, not direction.
    both: one model per side, combined by `CombineConfig`. Invalid windows are excluded."""
    kind: Literal["bracket", "touch"] = Field("bracket", description="bracket = target hit before stop within H (matches the backtest); touch = legacy target-touch label")
    target_bps: Union[int, float] = Field(15, description="Target distance d (bps); any value in (0, TARGET_BPS_MAX]. Labels are computed on load, so no re-preparation is needed")
    horizon_s: int = 300
    stop_mult: Optional[float] = Field(1.0, description="bracket: stop distance as a multiple of the target distance (null = no stop). The backtest uses the same value")
    side: Literal["fall", "rise", "both"] = Field("fall", description="Which label(s) to model: fall (short), rise (long), or both (two models + combination rule)")

    @field_validator("stop_mult")
    @classmethod
    def _lstop(cls, v):
        if v is not None and v not in STOP_MULT_OPTIONS:
            raise ValueError(f"label stop_mult must be one of {STOP_MULT_OPTIONS} or null")
        return v

    @field_validator("target_bps")
    @classmethod
    def _t(cls, v):
        v = float(v)
        if not (0 < v <= TARGET_BPS_MAX):     # also rejects NaN
            raise ValueError(f"target_bps must be > 0 and <= {TARGET_BPS_MAX:g}")
        v = round(v, 6)
        return int(v) if v.is_integer() else v   # whole numbers stay ints: configs/summaries of earlier runs unchanged

    @field_validator("horizon_s")
    @classmethod
    def _h(cls, v):
        if v not in HORIZON_S_OPTIONS:
            raise ValueError(f"horizon_s must be one of {HORIZON_S_OPTIONS}")
        return v


# ---------------------------------------------------------------- split
ROLL_TRAIN_PRESETS_S = [1800, 3600, 6 * 3600, 86400, 3 * 86400, 7 * 86400, 14 * 86400, 30 * 86400, 60 * 86400]
ROLL_TEST_PRESETS_S = [600, 1800, 3600, 6 * 3600, 86400, 3 * 86400, 7 * 86400]


class SplitConfig(_Base):
    mode: Literal["chronological", "walk_forward", "rolling"] = "chronological"
    roll_train_s: int = Field(7 * 86400, ge=600, le=180 * 86400, description="Rolling: training window length (s) before each test block")
    roll_test_s: int = Field(86400, ge=10, le=60 * 86400, description="Rolling: test block length = retrain step (s); must be >= look-ahead H")
    roll_scheme: Literal["rolling", "expanding"] = Field("rolling", description="Rolling: fixed-length or expanding training window")
    roll_inner_val_frac: float = Field(0.2, ge=0.05, le=0.5, description="Rolling: last fraction of each training window used as purged inner validation")
    holdout_frac: float = Field(0.25, ge=0.0, le=0.6, description="Rolling: last fraction of the period reported as the final holdout segment")
    max_windows: int = Field(10000, ge=1, le=10000, description="Rolling: refuse layouts with more windows than this")
    train_frac: float = Field(0.6, gt=0.1, lt=0.9)
    val_frac: float = Field(0.2, gt=0.05, lt=0.5)
    align_to_days: bool = Field(True, description="Snap split boundaries to UTC midnight when the period spans >= 5 days")
    embargo_s: int = Field(60, ge=0, le=86400, description="Extra gap after purging, before each held-out boundary (s)")
    wf_folds: int = Field(4, ge=2, le=20, description="Walk-forward folds inside train+validation (test untouched)")
    wf_scheme: Literal["expanding", "rolling"] = "expanding"

    @model_validator(mode="after")
    def _fr(self):
        if self.train_frac + self.val_frac >= 0.95:
            raise ValueError("train_frac + val_frac must leave >= 5% for the test period")
        return self


# ---------------------------------------------------------------- model
class ModelConfig(_Base):
    type: str = "lightgbm"
    params: dict = Field(default_factory=dict, description="Model hyperparameters; validated by the model registry")
    device: Literal["auto", "cpu", "cuda"] = "auto"
    seed: int = 42
    max_train_rows: Optional[int] = Field(None, ge=1000, description="Optional chronological-stratified subsample cap for training rows")
    calibration: Literal["none", "platt", "isotonic"] = Field(
        "none", description="Post-hoc calibration fitted on the validation set (SVC defaults to platt)")

    @field_validator("type")
    @classmethod
    def _type(cls, v):
        v = {"lgboost": "lightgbm", "lgbm": "lightgbm", "xgb": "xgboost", "rf": "random_forest"}.get(v.lower(), v.lower())
        if v not in MODEL_TYPES:
            raise ValueError(f"model type must be one of {MODEL_TYPES}")
        return v


# ---------------------------------------------------------------- trading policy / backtest
class FeeConfig(_Base):
    taker_bps: float = Field(0.9, ge=0, le=50, description="Taker fee per side (bps of notional)")
    maker_bps: Optional[float] = Field(
        None, ge=-1, le=50, description="Maker fee (bps of notional) for resting limit take-profit exits (exit_fill = limit / "
                                        "exact); negative = rebate. null = the instrument default")
    source: str = Field("user-supplied / unverified for your account", description="Where the fee number comes from")
    as_of: str = Field("2026-11-03", description="Date the fee assumption refers to")
    note: str = Field(
        "Hyperliquid docs (https://hyperliquid.gitbook.io/hyperliquid-docs/trading/fees, retrieved 2026-11-03): base "
        "perp tier-0 taker 4.5 bps; HIP-3 growth-mode all-in taker 0.45-0.9 bps. Live meta (2026-11-03) showed xyz:SP500 "
        "in growth mode. Actual rate depends on account tier, staking, deployer fee scale; verify before relying on it.")


class BacktestConfig(_Base):
    threshold_mode: Literal["fixed", "val_top_quantile", "val_max_net"] = Field(
        "val_top_quantile", description="How the entry probability threshold is chosen (validation only)")
    threshold: float = Field(0.5, ge=0, le=1, description="Entry threshold when mode = fixed")
    top_quantile: float = Field(0.05, gt=0, lt=1, description="Fraction of validation decisions above the threshold when mode = val_top_quantile")
    target_bps: Optional[float] = Field(None, gt=0, le=500, description="Take-profit distance; default = label target distance")
    stop_mult: Optional[float] = Field(1.0, description="Stop distance as a multiple of the target distance; null = no stop")
    time_exit_s: Optional[int] = Field(None, ge=1, le=86400, description="Time exit after entry fill (s); default = label horizon")
    reference: Literal["entry_fill", "signal_bid"] = Field("entry_fill", description="Price that target/stop distances are measured from")
    trigger: Literal["vwap", "touch"] = Field(
        "vwap", description="Exit trigger price: depth-walked cover VWAP for the full size (conservative) or best ask")
    exit_fill: Literal["limit", "market", "exact"] = Field(
        "limit", description="limit (default) = market entry, take-profit is a resting limit order at the target price "
                             "(fills when the price trades through it, maker fee); stops and time exits are market orders "
                             "(taker). market = target/stop send a taker order that fills after exit latency by walking "
                             "the book (runs before 2026-11-10). exact = target AND stop close at exactly the barrier "
                             "price (target maker fee, stop taker; optimistic for stops). Time exits are always market")
    entry_book: Literal["next", "asof"] = Field(
        "next", description="Book the entry fills on (and the bracket label's reference price): next = first snapshot observed "
                            "after the signal and the order arrival (no look-ahead); asof = last snapshot <= arrival (runs before "
                            "2026-11-09; on thinned books this is often the stale snapshot the signal saw: leaks the next mid move)")
    latency_entry_ms: int = Field(500, ge=0, le=60000)
    latency_exit_ms: int = Field(500, ge=0, le=60000)
    size: float = Field(1.0, gt=0, le=10_000_000, description="Order size per trade, in `size_unit` units")
    size_unit: Literal["contracts", "usd"] = Field(
        "contracts", description="contracts = fixed number of index units per trade; usd = fixed notional per trade, "
                                 "quantity = size / signal-time price (best bid for a short, best ask for a long)")
    partial_fills: bool = Field(True, description="Fill only visible depth (partial) instead of rejecting when depth < size")
    extra_slippage_bps: float = Field(0.0, ge=0, le=100, description="Additional slippage per side ON TOP of observed depth-walk impact")
    fees: FeeConfig = Field(default_factory=FeeConfig)
    include_funding: bool = True
    max_positions: int = Field(1, ge=1, le=50, description="Concurrent open positions (1 = no overlapping trades)")
    cooldown_s: int = Field(0, ge=0, le=86400, description="Minimum time between an exit and the next entry (s)")
    min_entry_gap_s: int = Field(0, ge=0, le=86400, description="Minimum time between consecutive entry signals (s), measured from the last entry, not the last exit")
    execution: Literal["taker"] = Field("taker", description="Entries are always taker orders (maker entries need a queue model this data cannot support; see experiments/maker_sim.py). Exits: see exit_fill")

    @field_validator("stop_mult")
    @classmethod
    def _stop(cls, v):
        if v is not None and v not in STOP_MULT_OPTIONS:
            raise ValueError(f"stop_mult must be one of {STOP_MULT_OPTIONS} or null")
        return v

    @model_validator(mode="after")
    def _size(self):
        if self.size_unit == "contracts" and self.size > 10000:
            raise ValueError("size in contracts must be <= 10000 (use size_unit = usd for a dollar notional)")
        return self


class CombineConfig(_Base):
    """How fall and rise model scores become one signal stream (label.side == "both"). Trading policy only:
    every threshold is chosen on validation (or each rolling window's inner validation)."""
    rule: Literal["exclusive", "difference", "stronger"] = Field(
        "exclusive", description="exclusive: short if only fall fires, long if only rise fires, skip if both; "
                                 "difference: direction score logit(p_fall)-logit(p_rise), short in its top tail, long in its bottom tail; "
                                 "stronger: if both fire take the side whose score exceeds its threshold by more (in validation-quantile units)")
    top_quantile: float = Field(0.05, gt=0, lt=0.5, description="Per-side tail: each side's threshold = this upper quantile of its validation scores")
    vol_gate_quantile: float = Field(0.0, ge=0, lt=1, description="difference rule: only trade when max(p_fall, p_rise) is above this validation quantile (0 = off)")
    sides: Literal["both", "short_only", "long_only"] = Field("both", description="Restrict the combined signals to one side (for attribution)")


class ExperimentConfig(_Base):
    name: str = ""
    dataset: DatasetConfig
    label: LabelConfig = Field(default_factory=LabelConfig)
    lookback_s: int = 300
    decision_step_s: Optional[int] = Field(
        None, description="Keep only decision rows on this grid (s, multiple of the dataset grid step), e.g. 60 = one decision a minute. "
                          "Training, thresholds and backtests all use these rows. null = every dataset row")
    drop_features: list[str] = Field(
        default_factory=list, description="Feature columns removed before training (e.g. ones a previous run never used). "
                                          "Unknown names fail the run; empty = keep all")
    model: ModelConfig = Field(default_factory=ModelConfig)
    split: SplitConfig = Field(default_factory=SplitConfig)
    backtest: BacktestConfig = Field(default_factory=BacktestConfig)
    combine: CombineConfig = Field(default_factory=CombineConfig)
    run_baselines: bool = Field(True, description="Also fit dummy-prior and logistic-regression baselines on the same split")
    sensitivity: bool = Field(True, description="Run fee/slippage/latency sensitivity backtests")

    @field_validator("lookback_s")
    @classmethod
    def _lb(cls, v):
        if v not in LOOKBACK_S_OPTIONS:
            raise ValueError(f"lookback_s must be one of {LOOKBACK_S_OPTIONS}")
        return v

    @model_validator(mode="after")
    def _consistency(self):
        if self.dataset.instrument != DEFAULT_INSTRUMENT:
            # FeeConfig defaults describe xyz:SP500. Fee rate not given -> the instrument's default rate;
            # note not given -> the instrument's fee note (an explicit taker_bps is always kept).
            inst, f = INSTRUMENTS[self.dataset.instrument], self.backtest.fees
            given = f.model_fields_set if "fees" in self.backtest.model_fields_set else set()
            upd = {}
            if "taker_bps" not in given:
                upd |= {"taker_bps": inst["fee_bps"], "source": f"instrument default ({self.dataset.instrument})"}
            if "note" not in given:
                upd["note"] = inst["fee_note"] + "; verify for your account before relying on it."
            if upd:
                self.backtest.fees = f.model_copy(update=upd)
        if self.backtest.fees.maker_bps is None:
            self.backtest.fees = self.backtest.fees.model_copy(
                update={"maker_bps": float(INSTRUMENTS[self.dataset.instrument]["maker_fee_bps"])})
        if self.lookback_s > self.dataset.lookback_s:
            raise ValueError(f"experiment look-back {self.lookback_s}s exceeds the dataset's prepared look-back {self.dataset.lookback_s}s")
        if self.split.mode == "rolling" and self.split.roll_test_s < self.label.horizon_s:
            raise ValueError(f"rolling test block ({self.split.roll_test_s}s) must be >= look-ahead H ({self.label.horizon_s}s): "
                             "shorter blocks make labels inside a block nearly constant (the original repo's 10 s / 600 s flaw)")
        if self.label.horizon_s not in self.dataset.horizons_s:
            raise ValueError(f"horizon {self.label.horizon_s}s was not prepared in this dataset ({self.dataset.horizons_s})")
        if self.decision_step_s is not None:
            if self.dataset.sampling != "grid" or self.decision_step_s % self.dataset.sample_step_s:
                raise ValueError(f"decision_step_s ({self.decision_step_s}s) needs a grid dataset whose step divides it "
                                 f"(dataset: {self.dataset.sampling}/{self.dataset.sample_step_s}s)")
        if self.label.kind == "bracket":   # the label IS the trade: the backtest bracket may not silently differ
            b, lb = self.backtest, self.label
            bad = []
            if b.target_bps is not None and float(b.target_bps) != float(lb.target_bps):
                bad.append(f"backtest.target_bps={b.target_bps} vs label.target_bps={lb.target_bps}")
            if b.stop_mult != lb.stop_mult:
                bad.append(f"backtest.stop_mult={b.stop_mult} vs label.stop_mult={lb.stop_mult}")
            if b.time_exit_s is not None and b.time_exit_s != lb.horizon_s:
                bad.append(f"backtest.time_exit_s={b.time_exit_s} vs label.horizon_s={lb.horizon_s}")
            if bad:
                raise ValueError("bracket label: the backtest bracket must equal the label bracket (" + "; ".join(bad) +
                                 "). Use rebacktest for deliberate what-if variants, or label.kind = touch")
        return self

    def resolved_backtest(self) -> dict:
        b = self.backtest.model_dump()
        b["target_bps"] = b["target_bps"] or float(self.label.target_bps)
        b["time_exit_s"] = b["time_exit_s"] or int(self.label.horizon_s)
        return b


def stored_experiment_config(d: dict) -> "ExperimentConfig":
    """Parse a config saved by an earlier run. Configs written before label.kind existed used the touch label
    (and no decision_step_s); they are read as such so old runs re-backtest exactly as they ran. Configs without
    backtest.entry_book used the as-of entry book (and as-of label reference). Configs without backtest.exit_fill used
    market exits; configs without fees.maker_bps charged the taker fee on every leg (maker = taker keeps that)."""
    d = json.loads(json.dumps(d))
    lab = d.setdefault("label", {})
    lab.setdefault("kind", "touch")
    d.setdefault("backtest", {}).setdefault("entry_book", "asof")    # runs before 2026-11-09 filled on the as-of book
    d["backtest"].setdefault("exit_fill", "market")                  # runs before 2026-11-10: market exits
    fees = d["backtest"].setdefault("fees", {})
    if fees.get("maker_bps") is None and "taker_bps" in fees:         # runs before 2026-11-10: taker fee on every leg
        fees["maker_bps"] = fees["taker_bps"]
    if lab["kind"] == "touch":
        lab.setdefault("stop_mult", d.get("backtest", {}).get("stop_mult", 1.0))
    return ExperimentConfig(**d)


def windows_for(lookback_s: int) -> list[int]:
    """Rolling windows used for a look-back L: standard windows <= L, plus L itself."""
    return sorted({w for w in ROLLING_WINDOWS_S if w <= lookback_s} | {lookback_s})


def ensure_dirs():
    for p in (WORK_DIR, PREP_DIR, RUNS_DIR, LOG_DIR):
        p.mkdir(parents=True, exist_ok=True)
