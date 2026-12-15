# hftlab — local experiment manager for Hyperliquid xyz:SP500 L2 research

`hftlab/` is a local, single-user web application for researching **short-horizon downward-move
classifiers** on recorded Hyperliquid `xyz:SP500` L2 order-book data (2026-04-09 … 2026-11-02).
It covers dataset preparation and validation, causal features, leakage-safe splits, nine model
families plus baselines, background training with live logs, classification evaluation, a
snapshot-driven taker backtest, SQLite experiment tracking, and self-contained HTML reports.

It is a **research tool**. It has no exchange connectivity and places no orders. Historical L2
snapshots cannot show whether a strategy is executable or profitable.

---

## 1. Setup

Requirements: Windows/Linux/macOS, Python 3.12, [uv](https://docs.astral.sh/uv/). An NVIDIA GPU
is optional; it is used for PyTorch models and XGBoost when present.

```bash
uv sync                      # creates .venv from pyproject.toml + uv.lock (pinned versions, torch cu124)
```

The pinned versions are in `pyproject.toml` and `uv.lock`. Torch is installed from the PyTorch
cu124 index. On a machine without CUDA it still runs, but on the CPU only.

## 2. Commands

```bash
# launch the dashboard (also starts the background worker process)
.venv/Scripts/python -m hftlab.server          # Windows
.venv/bin/python -m hftlab.server              # Linux/macOS
# -> open http://127.0.0.1:8765

# run the worker on its own (e.g. if the server was started with HFTLAB_NO_WORKER=1)
.venv/Scripts/python -m hftlab.worker

# tests (unit + integration + end-to-end smoke on SYNTHETIC data, ~3.5 min)
.venv/Scripts/python -m pytest -q
```

Environment variables (all optional):

| variable | default | meaning |
|---|---|---|
| `HFTLAB_RAW_DIR` | `data/cryptohftdata/daily` | xyz:SP500 raw data root (read-only) |
| `HFTLAB_HL_DIR` | `data/cryptohftdata/hl` | root of the other instruments' raw data (`<root>/<SYM>/<kind>/<day>.parquet`) |
| `HFTLAB_WORK_DIR` | `lab/` | prepared caches, runs, logs, SQLite DB |
| `HFTLAB_PORT` | `8765` | dashboard port (binds to 127.0.0.1 only) |
| `HFTLAB_NO_WORKER` | unset | `1` = do not auto-start the worker |

On Windows, set `PYTHONIOENCODING=utf8` if console output shows encoding errors.

### Instruments (`dataset.instrument`, added 2026-11-05)

| instrument | raw dir | default taker / maker fee per side | notes |
|---|---|---|---|
| `xyz:SP500` (default) | `HFTLAB_RAW_DIR` | 0.9 / 0.3 bps (HIP-3 growth mode; maker derived, see Fees) | original instrument |
| `BTC` | `HFTLAB_HL_DIR/BTC` | 4.5 / 1.5 bps (base perp tier 0) | book thinned to ≤ 1 snapshot / 5 s at download (`experiments/download_hl_crypto.py`) |
| `SOL` (added 2026-11-09) | `HFTLAB_HL_DIR/SOL` | 4.5 / 1.5 bps (base perp tier 0) | same download / thinning as BTC; 209 days 04-09..11-04 (04-12 missing) |

* Pick the instrument on the Dataset tab. Changing it reloads the available-range card and sets
  the backtest fee to the instrument default. In configs or the API, a missing
  `backtest.fees.taker_bps` / `maker_bps` resolves to the instrument default; an explicit value is kept.
* Every instrument except xyz:SP500 gets its own cleaned-market cache
  (`prepared/market/<MARKET_VERSION>_<SYM>`) and its own feature/label/sequence keys and dataset
  ids. xyz:SP500 keys and paths are unchanged, so existing caches and runs stay valid.
* The experiments table has an instrument column and filter. Existing DB rows are migrated as
  xyz:SP500.
* BTC raw snapshot cadence matches xyz:SP500 (0.54 s → 5.4 s switch 06-15..06-21). After 5 s
  thinning the stored BTC book is ~4.9 s before the switch and 5.39 s after, so features that
  count book updates (`intensity`, `deep_book` churn) still shift somewhat across 06-16..06-21.
* To add ETH (already downloaded), add an entry to `config.INSTRUMENTS`.

## 3. Raw data schema (findings from inspection, 2026-11-03)

`data/cryptohftdata/daily/<kind>/<YYYY-MM-DD>.parquet` contains one file per UTC day. The raw files are never modified.

| kind | content | notes |
|---|---|---|
| `orderbook` | **full 20-level snapshots** (`event_type == "snapshot"` only), 40 rows per snapshot | No incremental diffs, so there is nothing to replay and no update-id continuity to check. `received_time` = collector clock (ns); `event_time` = exchange clock (ms). `price`/`quantity` are strings. Cadence: ~0.54 s until mid-June 2026, then ~2–5.4 s. Some snapshots are duplicated (same `event_time` received twice). Gaps up to minutes; one ~3 h gap on 2026-09-21. No crossed, locked, or nonpositive books were found in the sampled days. |
| `trades` | every trade | `trade_time` (ms), `received_time` (ns), `is_buyer_maker=True` ⇒ seller was the aggressor |
| `mark_price` | mark, oracle index, funding rate, ~15 s | `event_time` mixes ns and ms, so `received_time` is used |
| `open_interest` | `sum_open_interest` (contracts), same rows/clock as `mark_price` (~5 s until mid-June, then ~15 s) | Files are not guaranteed sorted, so they are sorted by `received_time`. `timestamp` sometimes differs from `received_time`; `received_time` is used. |

Days 2026-04-01…04-08 and 04-10 are empty placeholder files (~600 bytes) and are treated as missing.

## 4. Architecture

```
hftlab/
  config.py     pydantic schemas (dataset / label / split / model / backtest), option lists, versions, paths
  market.py     raw -> cleaned snapshot tables + per-day quality report (cache layer 1)
  orderflow.py  volume profile (POC/VA/HVN/LVN), footprint imbalance, CVD divergence kernels (numba)
  footprint.py  footprint chart (HTML/SVG) from trades + L2 snapshots; CLI
  features.py   causal tabular features, forward label inputs, sequence base grid (per day, with +-1 day context)
  dataset.py    cache layers 2-4 (features / label inputs / sequences / manifest), loading, book windows
  labels.py     forward min-ask on irregular timestamps (sparse-table range min), validity rules
  splits.py     chronological split, purging + embargo, walk-forward folds
  models.py     adapter interface, hyperparameter schemas/validation, sklearn / XGBoost / LightGBM adapters
  nets.py       PyTorch MLP, LSTM, GRU, temporal ResNet, Transformer; checkpoints; past-only sequences
  metrics.py    classification metrics with undefined-case handling, curves, calibration, slices
  backtest.py   snapshot-driven taker backtest with depth walking, latency, fees, funding
  experiment.py end-to-end experiment orchestration, threshold selection, sensitivity, artifacts
  report.py     self-contained HTML report ("Drop snapchart") + JSON/CSV
  svg.py        dependency-free inline SVG charts for reports
  store.py      SQLite: jobs, experiments, presets, test-set access log
  worker.py     background worker: claims jobs, runs each in a child process, logs, cancellation
  server.py     FastAPI JSON API + static dashboard (static/index.html)
tests/          pytest suite (synthetic data only)
```

**Processes.** The UI server only reads and writes SQLite and files. `hftlab.worker` is a separate
OS process that the server starts automatically. It runs each job in its own **child process**, so
a cancelled or crashing job cannot take down the worker. Logs go to `lab/logs/<job>.log` and
`lab/logs/app.log`. The terminal panel at the bottom of the UI tails these files.

**Cache layers** (`lab/prepared/`). Each key is a stable hash of the configuration, the code/schema
version constants in `config.py`, and the raw-file identity (size + mtime) of the days it reads.

1. `market/<MARKET_VERSION>/` — cleaned snapshots, trades and mark data, plus a quality JSON per day.
2. `features/<key>/<day>.parquet` — causal features.
3. `labels/<key>/<day>.parquet` — forward min-ask / max-bid / end-ask per horizon, with validity and
   the reason a window is invalid. The binary label for any target `d` is a strict comparison
   computed on load, so every target distance shares one cache.
   Since 2026-11-09 `label.target_bps` accepts any value in (0, 500] bps (e.g. 7.5), not only the
   presets in `TARGET_BPS_OPTIONS`; the presets remain as UI suggestions and as the columns of the
   Dataset-tab prevalence table. In the batch grid, add extra target values in the box under the
   target chips.
4. `seq/<key>/<day>.parquet` — sequence base grid. `datasets/<id>/manifest.json` holds files,
   coverage, quality, usable counts and the prevalence for every (H, d) pair.

Processing is per UTC day. Each day loads the neighbouring days as context, which gives past
context for rolling features and future context for labels. All 207 days are never loaded into RAM at once. Training
loads only the columns for the chosen look-back. Seven months at a 5 s grid is ~3.6M rows × ~120
features, about 3.5 GB as float64.

**Experiment tracking.** Each run writes `lab/runs/<exp_id>/` containing `config.json`,
`result.json` (everything below), `metrics.json`, `predictions.parquet` (scores, labels, partition
and forward diagnostics), `trades_*.parquet`, model artifacts (`model/` etc.), `checkpoint.pt`
(torch models) and `report/`. `result.json` records: the resolved config, dataset id and
fingerprint, prep versions, cache keys, exact partitions with purge counts, features,
hyperparameters, seed, git commit plus a dirty flag, package versions, hardware and device used,
durations, training history, metrics, thresholds and how they were chosen, the backtest config and
results, sensitivity, warnings, and how many times the test window has been evaluated.

**Re-backtesting without retraining** (`hftlab/rebacktest.py`). A finished run can be backtested again with other
trading-policy settings. It reuses the saved out-of-sample scores in `predictions.parquet`, so nothing is retrained.
The `model/` files are not used, because in rolling mode they hold only the last window's model. With no
overrides it reproduces the experiment's own backtest exactly (tested for every split mode and side).

```bash
.venv/Scripts/python -m hftlab.rebacktest exp_... --set stop_mult=1.5 --set fees.taker_bps=0.45 --partitions val
.venv/Scripts/python -m hftlab.rebacktest exp_... --variants grid.json --roles all   # {"name": {overrides}, ...}
```

```python
from hftlab.rebacktest import rebacktest, rebacktest_many
r = rebacktest_many("exp_...", {"lat0": {"latency_entry_ms": 0, "latency_exit_ms": 0}, "tp10": {"target_bps": 10}})
r["table"]   # one row per variant x role x partition
```

Any `BacktestConfig` field can be overridden, and overrides are validated by the same schema. Thresholds are
still chosen on validation only. In a single-split run, `threshold_mode`, `top_quantile` and `threshold` are
re-applied to the saved validation scores. In a rolling run, the inner-validation scores are not saved, so only
`threshold_mode=fixed` or the original threshold settings are allowed. For `side=both`, the saved combined
signals are used and the threshold fields are ignored. Results go to `lab/runs/<exp_id>/rebacktests/<rb_id>/`
(`result.json`, `summary.csv`, trades). Every run that includes `test` is logged in `test_access`. Use `--partitions
val` while comparing policies.

## 5. Definitions and assumptions

All of these are explicit settings (`config.py`) and appear in every report.

### Label

```
target_price(t) = b_t · (1 − d / 10,000)
y_t = 1  iff  min{ a_u : t < u ≤ t + H } < target_price(t)    (strict <)
```

* `b_t` = best bid of the last **valid** snapshot at or before t. `a_u` = the best ask of each valid
  snapshot with timestamp u in the window. The future best ask is never replaced by the mid or
  the bid.
* The window is time-based (`searchsorted` on timestamps), not row-based.
* **Invalid, excluded (never labelled 0):** no valid book at or before t; a book older than `stale_s`
  (30 s) at t; any gap between valid snapshots longer than `max_gap_s` (30 s) that overlaps
  [t, t+H], including gaps spanning t and t+H; no observation in the window; no observation at or
  after t+H in the loaded data (end-of-data truncation); t+H past the period end. Crossed and
  corrupted snapshots are removed first, so they act as gaps. Locked books are kept and flagged
  (`drop_locked` makes them invalid).
* Price paths between snapshots are not observed. A label hit is an observed opportunity in the
  recorded snapshots, not a guaranteed fill.

### Rise label and fall + rise combination (`label.side`)

* `fall` (default): the short-opportunity label above.
* `rise`: the mirror image, a long opportunity:
  `y_t = 1 iff max{ b_u : t < u ≤ t+H } > a_t · (1 + d/10,000)` (strict). It shares every validity rule
  with the fall label, so both are defined on the same rows. A single rise model trades **long**: it
  buys from asks, sells into bids, places the target above and the stop below the entry, triggers on
  the executable sell price, and pays positive funding.
* `both`: two models of the selected type (fall and rise) are trained on identical rows and splits:
  the fixed split, or every rolling window. `combine.rule` turns them into one signal stream:
  * `exclusive`: short if only the fall model fires, long if only the rise model fires, skip if both fire;
  * `difference`: direction score logit(p_fall) − logit(p_rise). Short in its top validation tail, long
    in its bottom tail, with an optional activity gate on max(p_fall, p_rise);
  * `stronger`: if both fire, take the side whose score sits further above its own threshold,
    measured in validation-quantile units so the two models' scales are comparable.
  Each side's threshold is the top `combine.top_quantile` of its validation scores. `combine.sides`
  can restrict trading to one side, for attribution. All signals go through one backtest with a
  shared position limit.
* Reports for `both` compare **combined**, **fall-only short** and **rise-only long** on the same rows,
  plus a **random-direction control** (same entry times as the combined signals, random side). They
  also show direction diagnostics: the rate at which both models fire, the rate at which both targets
  are hit, the correlation between the two scores, wrong-side rates, and the **direction AUC**. That
  is the AUC of logit(p_fall) − logit(p_rise) on rows where exactly one target was hit. 0.5 means the
  pair cannot tell a fall from a rise, however good each model's own AUC looks, because those AUCs
  mostly measure volatility.
* Floating-point note: target prices are rounded to 1e-9, so a price exactly on the target level
  compares exactly (`10000 · 1.001` would otherwise be `10009.999999999998`).

### Clock and sampling
* By default the timeline is the collector's **receive time** (`clock="received"`), i.e. what could
  have been known. The exchange clock is optional. Receive time lags exchange time by ~0.4–1.2 s.
* Decisions are taken on a fixed grid (default every 5 s, using the latest book) or at every
  snapshot. A grid keeps rows comparable across the cadence change in June.
* The UI shows all times in UTC.

### Features (`FEATURE_GROUPS`; every value at t uses data at or before t, which is unit-tested)
* `book`: spread (abs, bps), microprice offset (bps), book age, feed lag, locked flag.
* `depth`: OBI and log depth ratio at L1/L3/L5/L*depth*; original-repo weighted OBI (0.9/0.1,
  0.7/0.2/0.1, 0.5/0.3/0.2); depth within 1/2/5 bps of mid; book width; depth slope and slope
  ratio; rolling mean and std of OBI and spread.
* `returns`: mid log-returns and realized volatility (base-grid squared returns, per √hour) over
  past windows.
* `rise`: original-repo rise ratio = change in ask1 over the **past** window (causal). The
  forward-looking "rise/drop after the look-ahead" is stored only as a diagnostic in
  `predictions.parquet` (`fwd_rise_bps`, `fwd_drop_bps`). It is never a feature.
* `intensity`: snapshot count and L1-change count per window.
* `quote_ofi`: L1 order-flow imbalance from **quote changes** (Cont–Kukanov–Stoikov),
  depth-normalised. This is not trade flow.
* `trades`: real trade flow from the trade stream: signed volume, volume, count, imbalance, VWAP gap.
* `trades` (extended): buy and sell volume separately, count imbalance, average log trade size,
  time since the last trade, last-trade price vs mid, and trade-price return over each window.
* `mark`: funding rate (bps) and its change, mark–oracle-index basis and its change, mark and
  oracle-index returns, book mid vs oracle index (bps), mark-feed age. Windows of 60 s and longer
  only (the feed updates every 5–15 s). Values older than 2 min are NaN and imputed by the
  train-fitted imputer.
* `oi`: open-interest change (log, bps) per window, OI change signed by the price move over the
  same window (separates new shorts on a falling price from short covering), z-score of current OI
  within the window, OI-feed age. Windows of 60 s and longer.
* `time`: hour of day (sin/cos), weekday, and a US cash-session flag. The session flag uses fixed
  UTC 13:30–20:00, which matches US daylight time only.
* `orderflow` (added 2026-11-09, `hftlab/orderflow.py`, prefix `of_`, trades only): footprint,
  volume profile and cumulative delta. Price bins are log-spaced in bps (`config.ORDERFLOW_*`: SP500
  footprint 0.25 bps / profile 0.5 bps; crypto 0.5 / 2 bps). The reference price is the last
  trade at t, not the as-of book mid, because the book can be seconds old.
  - `of_vp_<scope>_*` is the volume profile of trades in the scope. Scopes: `w300`..`w1200`
    (rolling), `sess` (since 00:00 UTC) and `prev` (whole previous UTC day). Columns:
    `poc/vah/val_dist_bps` (level − price), `va_width_bps`, `va_pos` (0 = VAL, 1 = VAH), and
    `hvn_up/dn_bps`, `lvn_up/dn_bps` (nearest node above / below; NaN if none). `vol_at_px` is
    smoothed volume at the price ÷ profile max (≈1 inside an HVN, ≈0 inside an LVN). `vol_skew` is
    (volume above − below) ÷ total.
    POC = bin with the most volume. Value area = grown from the POC by the larger neighbouring bin
    until it holds ≥ 70 %. HVN / LVN = local max ≥ 1.5× / interior local min ≤ 0.5× the mean
    bin volume, on the [1,2,1]/4-smoothed profile.
  - `of_fp_w30..w300_*` is the footprint of the window. Diagonal imbalance at 3:1: buy at p if
    ask-vol[p] ≥ 3 × bid-vol[p−1], sell at p if bid-vol[p] ≥ 3 × ask-vol[p+1]. Columns: longest
    buy / sell imbalance stack, net imbalance count per bin, POC position in the range, and delta
    and volume share of the highest / lowest price bin (absorption / exhaustion).
  - `of_cvd_sess_imb` is session cumulative delta ÷ session volume.
  - `of_div_{pos_gap,bear,bull}_w60..w1200` measure price/CVD divergence. `bear` = CVD shortfall
    from its window high while price prints a new window high, ÷ window volume. `bull` mirrors it
    at lows. `pos_gap` = price position in its window range − CVD position in its range.
    Divergence is fed to the model as a warning feature. It is never traded alone.
  - Aggressor side comes from the trade feed's `is_buyer_maker` flag, which is exchange-reported,
    not inferred. The book is MBP (aggregated levels + order counts), not MBO. Queue position and
    individual order adds, modifications and cancels are not observable from this data.
  - Parameters (2026-11-10): `dataset.orderflow` = optional overrides `fp_bin_bps`, `vp_bin_bps`,
    `imb_ratio`, `va_frac`, `hvn_k`, `lvn_k` (null = instrument default). The Dataset tab has an
    "Order-flow parameters" row for them; the placeholders show the defaults. Overrides change the
    feature cache key and dataset id. Empty overrides, or overrides without the `orderflow` group,
    leave ids unchanged.
* Footprint chart: `.venv/Scripts/python -m hftlab.footprint --inst SOL --start 2026-09-15T14:00
  --end 2026-09-15T16:00 --bar 300` writes a self-contained HTML/SVG to `results/footprint/`.
  It shows bid × ask volume per price row and bar, delta-coloured cells, diagonal imbalances, the
  bar POC, and resting L2 depth at bar close. It also has a range volume profile (POC / VA / HVN /
  LVN), a delta-per-bar panel, and a CVD panel with divergence marks. The rules match the features.
  The dashboard draws the same chart in the Dataset tab ("Footprint chart" card, up to 120 bars;
  `GET /api/footprint?instrument=&start=&end=&bar_s=&bin=&ratio=&div_bars=`).
* Presets saved with the old `context` group are mapped to `mark` + `time` automatically.
* Windows: 10/30/60/120/300/600/900/1200 s, limited to the experiment's look-back plus the
  look-back itself. A decision also needs `look-back` seconds of continuous history since the last
  snapshot gap longer than `history_gap_s` (300 s).

### Sequences (LSTM/GRU/ResNet/Attention)
The base grid has one point every `seq_resolution_s` (default 5 s). Each point holds the book as of
that time plus trade and quote-flow sums over the preceding step. For a decision at t, the input
is the `seq_len = look-back / (resolution · seq_stride)` grid points ending at the last point ≤ t,
which makes it past-only. Steps that are stale or missing are zeroed and carry a mask channel
(the Transformer also uses them as a key-padding mask). Channel normalisation uses grid points
before the end of the training partition only. The UI preview shows `seq_len` and the effective
resolution. For example, look-back 1200 s at 5 s gives 240 steps; with stride 4 it gives 60 steps
at 20 s.

### Rolling-window retraining (`split.mode = "rolling"`)

This mode is the original repo's scheme (retrain on recent data, predict the next block), changed
following the 2026-11-03 analysis of its pros and cons:

| original repo (`model_fitting.ipynb`) | problem | hftlab rolling mode |
|---|---|---|
| train last 1800 s, test next 10 s, step 10 s | 99.4% overlap between consecutive windows; ~660 highly correlated "tests" | train window `roll_train_s` (presets 30 min … 60 d, rolling or expanding); test block `roll_test_s`; step = one test block, so test blocks never overlap |
| no gap between train and test | the last 600 s of training labels look into the test block (leak) | purge gap = H + embargo: every training and inner-validation label window closes before the next stage starts |
| test block 10 s inside a 600 s label | labels in a block are nearly constant; per-block accuracy is 0 or 1 | `roll_test_s >= H` is enforced by config validation (the API rejects 10 s / 600 s) |
| `GridSearchCV(cv=5)` KFold in the window | validates on the past with a model trained on the future | chronological, purged inner validation = the last `roll_inner_val_frac` of each window; used for early stopping, calibration and the threshold |
| per-block accuracy / F1 | F1 = 0 when a block has no positives | all out-of-sample predictions are pooled before metrics; per-window AUC is shown only as a stability diagnostic |
| no naive baseline | can't tell skill from persistence | dummy prior, logistic regression, and a causal **last-observable-label** persistence baseline (label of the latest sample whose window has fully elapsed) on the same windows |
| one morning | no generalisation evidence | any period; the last `holdout_frac` is a final holdout segment reported separately from development |

Learned preprocessing is refit inside every window, on that window's own training rows. Trades are
simulated per test block and never cross the block's end. Report tables label results as
"development OOS" and "final holdout OOS". Model artifacts, history and importance come from the
last window. Seeds are `seed + window index`. Every window refits the model and both baselines.
For example, seven months with a 1-day block is 195 windows and 585 fits; the preview shows this
before launch.

### Splits and leakage control
* Chronological train/val/test fractions (default 60/20/20). Boundaries snap to UTC midnight when
  the period is 5 days or longer. There are never random splits.
* **Purging:** a train sample is dropped if `t + H + embargo` passes the validation start. The same
  rule applies to validation samples at the test boundary. The embargo defaults to 60 s.
* Causal features may use pre-boundary history, because that would have been available live. All
  *learned* preprocessing (median imputer, scaler, class weights, sequence normalisation,
  volatility-regime cut-offs) is fitted on the training partition. Calibration, early stopping and
  the entry threshold use validation only.
* Modes: `chronological` (single train/val/test), `walk_forward` (+ folds inside train+val), and
  `rolling` (described above).
* Optional walk-forward (expanding or rolling) folds inside train+val, for tabular models. These
  report classification only. The test partition is never used.
* Each time a test window is scored, it is logged in the `test_access` table. Reports and the
  experiments table show how many times that window has been evaluated.
* Class imbalance is handled with training-set prevalence only (`scale_pos_weight=auto`,
  `class_weight`). The UI and reports show positive prevalence per partition. Weighted models are
  flagged as producing **scores**, not calibrated probabilities. SVC always outputs a score; Platt
  calibration fitted on validation is applied by default.

### Models
| UI name | implementation |
|---|---|
| XGBoost | `xgboost.train`, hist, GPU if available, early stopping on validation log loss |
| LightGBM ("LGBoost") | `lightgbm.train`, deterministic, early stopping |
| Random Forest | sklearn, trees grown in 10 warm-start chunks (enables cancellation and progress) |
| SVC | sklearn kernel SVC on a bounded subsample (`max_rows`, default 20k). It is **never** run on millions of rows. Output = sigmoid(decision function) + validation Platt |
| MLP | PyTorch, configurable layers, activation, dropout, optimizer |
| LSTM / GRU | PyTorch, stacked recurrent layers on the sequence; last hidden state concatenated with tabular features → MLP head |
| ResNet | **temporal 1-D residual network**: Conv1d stem → N × (Conv1d-BN-ReLU-Dropout-Conv1d-BN + identity skip) → global average pool over time, concatenated with tabular features → head |
| Attention | **Transformer encoder**: linear embedding + sinusoidal or learned positional encoding, learned [CLS] token, pre-LN `TransformerEncoder` with a key-padding mask from the stale-step mask → CLS + tabular → head |
| baselines | dummy (training prevalence) and L2 logistic regression (interpretable), fitted on every run |

**Resume.** Only the PyTorch models write epoch checkpoints, so only they support "Resume". It
continues from the last completed epoch, optimizer state included. Tree and sklearn jobs show
"resume n/a" and restart from scratch on "Rerun".

### Backtest (short; taker entries, limit or market exits)
Event ordering per trade:
1. A signal fires when `score ≥ threshold`, no position or cooldown blocks it, and its latest
   possible exit falls before the partition end. Otherwise it is skipped (`boundary_skip`), so
   trades never cross partitions.
2. The order arrives at `t + latency_entry` and **sells into bids**, walking visible depth for the
   size. With partial fills allowed, a partial fill is used; otherwise the order is rejected.
3. Target and stop are measured from the **actual entry fill VWAP** by default:
   `target = ref·(1−tp)`, `stop = ref·(1+stop_mult·tp)`.
4. Each later snapshot is checked in order. The trigger is the **executable buy-to-cover price**:
   the depth-walked cover VWAP for the filled size by default, or the best ask. The first of
   target, stop and time exit wins.
5. **Exit fill** (`backtest.exit_fill`, added 2026-11-10; default `limit`):
   * `limit` (default for new runs): open with a market order, close at the target with a **limit
     order**. The take-profit rests at the target price from entry fill + `latency_exit`. It fills at
     exactly the target price at the first snapshot whose executable price is *through* the target.
     Touching the level is not a fill, which is a crude haircut for queue position. It pays the
     **maker fee** (`fees.maker_bps`) and no extra slippage. Stops and time exits stay market
     orders (taker), exactly as in `market`: a resting stop would not fill when price runs away,
     and a passive time exit would be adversely selected (see `experiments/maker_sim.py`).
   * `market` (all runs before 2026-11-10; stored configs without `exit_fill` re-run as `market`):
   the cover order arrives after `latency_exit` and **buys from asks** by walking depth. If the
   book is stale at that point, the next snapshot is used and the trade is flagged.
   Taker fee on every leg. the exit price usually differs from the target / stop
   price because of the exit latency and because snapshots ~5 s apart often show the price already
   past the barrier. `exit_fill = exact` instead books target and stop exits at exactly the barrier
   price at the trigger snapshot (resting bracket: no exit latency, no depth walk, no extra slippage
   on that leg; maker fee on the target leg, taker on the stop leg). Time exits stay market orders. `exact` is a best case,
   especially for stops; use it as an upper bound next to `market`. Selectable in the Backtest form,
   the re-backtest panel (including "compare market vs limit (vs exact)" and a maker-fee override)
   and `--set exit_fill=limit --set fees.maker_bps=1.5`. The sensitivity sweep adds an
   `exit_fill=market` / `exit_fill=limit` variant.
6. Costs are reported separately: observed book impact (best-price vs depth-walked fills), extra
   configured slippage per side, fees on fill notional (taker on the entry and on market exits,
   maker on limit take-profits), and funding. Funding is
   hourly at the last recorded rate × entry notional. A short receives a positive rate. This is an
   approximation of Hyperliquid's settlement.
7. Maker **entries** are not offered. A resting-entry fill model needs queue data that snapshots
   cannot provide, and `experiments/maker_sim.py` shows passive entries are adversely selected.

**Fees.** The default for xyz:SP500 is 0.9 bps per side taker (BTC: 4.5 bps, see Instruments), marked *user-supplied / unverified for your
account*. The source is the Hyperliquid docs (https://hyperliquid.gitbook.io/hyperliquid-docs/trading/fees,
retrieved 2026-11-03): the base perp tier-0 taker rate is 4.5 bps, and the HIP-3 growth-mode
all-in taker rate is 0.45–0.9 bps. The live meta on 2026-11-03 showed xyz:SP500 in growth mode.
Maker fees (docs re-checked 2026-11-10): base perp tier-0 maker 1.5 bps (BTC/ETH/SOL default).
HIP-3 growth mode does not state a maker rate. The docs' formula (1.5 bps × 0.1 growth-mode
factor × 1–2 deployer factor) gives 0.15–0.3 bps, and 0.3 bps is used as the xyz:SP500 default.
Stored configs without `fees.maker_bps` re-run with maker = taker, i.e. exactly as they ran.
Your rate depends on volume tier, staking and the deployer fee scale. The sensitivity analysis
covers 0 / 0.45 / 0.9 / 1.8 / 4.5 bps.

**Risk metrics.** The daily Sharpe uses calendar-day net PnL, with days without trades counted as
0, × √365 (24/7 market). The per-trade Sharpe is mean/std of net bps per trade. Both are very
noisy on short test periods.

## 6. Using the dashboard

1. **Dataset**: pick start and end (UTC), sampling, depth, look-back and feature groups. Press
   **Check cache** to see the dataset id and cache status, or **Prepare dataset** to run a
   background job. Its progress appears in the panel and the terminal. The quality summary shows
   raw vs usable counts, invalid-window reasons, the prevalence table, and per-day cadence and gaps.
   With the `orderflow` group ticked, the **Order-flow parameters** row overrides its bin sizes and
   thresholds. The **Footprint chart** card draws a footprint for any time range of the instrument.
2. **Experiment**: target d, look-ahead H, look-back, model and hyperparameters (validated, with
   tooltips), split, and trading policy. **Preview resources** shows rows, sequence length,
   device, RAM and warnings. **Run experiment** queues one run. Presets can be saved and loaded.
3. **Batch**: tick the values to sweep, press **Preview combinations**, then **Queue batch**. A
   batch is never launched without the second click, and it is capped at 200 runs.
4. **Jobs**: status, progress, cancel, rerun, and resume (torch only). Click a job id to stream
   only its log.
5. **Comparison**: sort and filter by model, period, d, H, look-back, status, validation metrics,
   **test** metrics (labelled), net PnL, drawdown and creation time. Select runs and press
   **Compare** to see side-by-side tables and equity curves.
6. **Details / Reports**: press **Drop snapchart** to regenerate the self-contained HTML report
   (download link) together with `metrics.json`, `config.json`, `result.json` and trade CSVs. A
   report is also generated automatically when every experiment completes.

## 7. Verified status (2026-11-04)

* `pytest`: label edge cases (strict inequality, bps, window boundaries, irregular timestamps,
  gaps, truncation, brute-force equivalence); feature causality (future raw data perturbed, past
  features unchanged); train-only preprocessing; purged split correctness; walk-forward isolation;
  cache invalidation (config, raw-file, version); prepared labels vs brute force on the cleaned
  book; short target/stop/time-exit accounting; fees and slippage on both legs; depth walking and
  partial fills; latency; one-position, cooldown and boundary rules; gap handling; job
  cancellation; failed-job reporting; API validation; batch preview not launching anything; and
  end-to-end runs of **all nine model families** plus baselines on a synthetic dataset; rolling
  layout (purge gap, non-overlapping blocks ≥ H, holdout segment, expanding vs rolling), the causal
  persistence baseline, a rolling end-to-end run, and causality of the new mark and OI features;
  rise-label edge cases (strict `>`, window boundaries, shared invalidity), long-side backtest
  accounting (target, stop, time exit, fees, funding sign, shared position limit), the three
  combination rules, the direction-AUC diagnostic, and end-to-end `side=rise` and `side=both`
  (chronological and rolling) runs.
* Real data: end-to-end runs through the server and worker on real xyz:SP500 periods. See the
  final status message of the build session for the exact runs.

## 8. Limitations and incomplete features

* Snapshot data: barrier touches between snapshots are invisible. The coarse cadence after June
  (2–5 s) limits how meaningful the 10–30 s look-ahead options are.
* There is no queue, hidden-liquidity or self-impact model. Maker execution is not supported.
* Walk-forward refits are not run for sequence models, because of runtime. Rolling mode does run
  sequence models, but every window retrains, so long periods are slow.
* Rolling mode does not support `val_max_net` threshold selection per window; it falls back to the
  top quantile of each window's inner-validation scores.
* Feature importance is model-native only (gain, |coef|, impurity). No SHAP/permutation
  explainability is included.
* PDF export is not implemented. The HTML report prints cleanly to PDF from a browser.
* Torch models cannot be reloaded from disk for new predictions outside the run. Their predictions
  are saved in `predictions.parquet`.
* GPU/cuDNN and multithreaded tree building can produce small run-to-run differences even with
  fixed seeds.

## 9. Troubleshooting

* **Jobs stay `queued`**: the worker is not running. Check `lab/logs/worker.out`, or start
  `python -m hftlab.worker` manually.
* **A job shows `failed: worker restarted while job was running`**: the worker was killed during a
  job. Rerun it (torch jobs can resume).
* **"No raw order-book data"**: the requested period is outside 2026-04-09 … 2026-11-02, or
  `HFTLAB_RAW_DIR` is wrong.
* **The train partition has 0 positives**: the period is too short or calm for that d/H. Use a
  longer period or a smaller target distance, and check the prevalence table on the Dataset tab.
* **Slow sequence models**: raise `seq_stride` or `train_sample_every`, or shorten the look-back.
* **Changed feature code**: bump `FEATURE_VERSION` (or `LABEL_VERSION`, etc.) in `config.py` to
  invalidate caches.
