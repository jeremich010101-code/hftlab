# hftlab — research report and conclusions

Status: 2026-11-10 (rev. 2). Covers the `hftlab/` experiment manager (built 2026-11-04 → 11-10), all 80
lab runs in `lab/hftlab.sqlite`, the offline diagnostics in `experiments/` (including the 2026-11-10
more-data test, the 9-month pooled walk-forward and the maker-entry simulation), and, briefly, the earlier pre-hftlab work (SGX A50,
Binance, IEX). Usage documentation is in [HFTLAB.md](HFTLAB.md).

---

## 1. Executive summary

* **Question:** can an ML model trained on Hyperliquid L2 snapshots + trades predict short-horizon moves
  well enough to trade them as a **taker**, net of fees?
* **Answer: no.**
  * 80 lab experiments: 3 instruments, 8 model families, targets 5–30 bps, horizons 300–1200 s.
  * ~30 offline diagnostics, including a 105-configuration more-data test and a 9-month walk-forward.
  * **0 runs with positive validation net PnL.** Across 81 walk-forward month × symbol × horizon cells,
    1 was net-positive (11 trades).
* **The signal is real, stable and small.**
  * A pooled BTC + ETH + SOL model on 9 monthly walk-forward blocks (Jan–Oct 2026) has positive
    out-of-sample IC in **9 of 9 months** at 60 s and 300 s for every coin (block t-stat 6.5–13).
  * At 1200 s it is positive in 8 of 9 months for BTC and ETH and 6 of 9 for SOL.
  * The most confident 0.5% of signals still earn only **+0.4 to +1.4 bps gross per trade**, against a
    9 bps taker round trip. Net is −7.7 to −8.9 bps per trade at every horizon.
* **High AUCs mislead.** The barrier-label AUCs (0.62–0.93) measure **volatility timing** ("a barrier will
  be hit soon"), not direction. The direction skill sits at 10–60 s, where the predictable move is
  5–40× smaller than fees.
* **The pipeline is sound.** An oracle (the true label as score) run through the same backtest earns
  +3.6 bps per trade with a 99% win rate.
* **One real artifact was found and fixed.** In 5 s-thinned books, trade features leaked the next mid. That
  leak produced all of SOL's apparent gross edge. `entry_book=next` is now the default.
* **Lack of data is ruled out.** 2–3× more history and pooling three coins add only +0.01–0.02 IC.

**Answer to "do we need to target HFT more?": no.**
* Taking liquidity is impossible: the signal is worth ≤ 1.5 bps against 1.8–9 bps of fees.
* At the fees we can get, market making loses even before adverse selection. Measured median L1
  spreads (SP500 0.13 bps, SOL 0.84, BTC 0.12) are below 2 × the tier-0 maker fee.
* A maker-entry simulation on the walk-forward signals (324 configurations, §9.4) confirms it.
  Passive fills are adversely selected by ~2 bps, and even the optimistic upper bound loses 1.6–3.0 bps
  per trade.
* Closing at the target with a maker limit order instead of a taker order (re-backtest of all 80 runs,
  §9.5) changes the median by −0.4 to +0.02 bps per trade. The fee saving is offset by the price
  overshoot that market exits got on 5 s snapshots. Still 0 runs profitable.
* Profitable market making on Hyperliquid needs institutional volume (> $500M / 14 days for 0 maker
  fee) and co-located infrastructure.
* **Recommended next direction:** horizons of 1 h to 1 d; new information (funding, basis, open
  interest, cross-asset, liquidations); models trained on pooled multi-asset history. Reuse hftlab's
  leak-safe evaluation stack. See §9.

---

## 2. Data and market facts

| instrument | source | days | book cadence | taker fee / side | maker fee / side | median L1 spread |
|---|---|---|---|---|---|---|
| xyz:SP500 (HIP-3, growth mode) | cryptohftdata | 206 (2026-04-09..11-02) | 0.54 s → 5.4 s after 06-16..06-21 | 0.9 bps (unverified) | ~0.15–0.3 bps | 0.13 bps (mean 0.23) |
| BTC perp | cryptohftdata | ~363 (2025-09-29..2026-02-28 + 04-08..11-04) | thinned to 5 s at download | 4.5 bps | 1.5 bps | 0.12 bps |
| ETH perp | same | ~363 | same | 4.5 bps | 1.5 bps | — |
| SOL perp | same | ~362 | same | 4.5 bps | 1.5 bps | 0.84 bps |

* Fees are the Hyperliquid tier-0 rates, checked against the docs on 2026-11-10. Maker fees fall to 0 only
  above $500M of 14-day volume. Rebates (−0.1 to −0.3 bps) require > 0.5% of total exchange maker
  volume. Growth mode cuts fees and rebates by ≥ 90%.
* The crypto provider has a gap from 2026-03-01 to 04-07 (no data of any kind). The Hyperliquid
  recorder (`experiments/record_hyperliquid.py`) died on 2026-11-03 after a DNS failure.
* Spreads were measured on the first 5 cleaned Oct/Nov 2026 days.

Typical move sizes:

| | 5 min | 10 min | 15 min | 20 min |
|---|---|---|---|---|
| SP500 median \|return\| (bps) | 1.4 | 2.1 | 2.6 | 3.1 |
| BTC median \|return\| (bps) | 4.9 | 7.0 | 8.6 | 10.0 |
| SOL median excursion, open → low (bps) | 5.9 | 9.4 | 12.2 | 14.4 |

Median move ÷ taker round trip at 10 min: SP500 1.17, BTC 0.78. Moves scale ≈ √t, fall and rise are
symmetric, and the US cash session is 1.5–2× more active than weekends.

**Snapshot-interval shift (06-16..06-21).** Features that count book updates (`n_snap_*`,
`n_l1chg_*`, `db_churn_*`, `book_age_s`) work as regime flags across the switch. Volatility, returns
and order-book imbalance are unaffected. The walk-forward and more-data tests show that removing the
unstable features changes nothing.

---

## 3. What hftlab is

A local single-user research app: FastAPI server + background worker + SQLite tracking + single-page
dashboard (`.venv/Scripts/python -m hftlab.server` → http://127.0.0.1:8765).

| layer | modules | what it does |
|---|---|---|
| data | `market.py`, `dataset.py`, `features.py`, `orderflow.py`, `labels.py` | raw cryptohftdata parquet → cleaned snapshots → causal features (13 groups, up to ~400 columns) → forward labels; 4 content-hashed cache layers; per-UTC-day processing |
| labels | `labels.py`, `direction.py` | touch / bracket (target-before-stop) labels; `side` = fall, rise or both (combine rules exclusive / difference / stronger, random-direction control, direction AUC) |
| splits | `splits.py`, `rolling.py` | chronological, walk-forward, or rolling retrain; purge = H + embargo; non-overlapping test blocks ≥ H; final holdout segment; persistence baseline |
| models | `models.py`, `nets.py` | XGBoost, LightGBM, RF, SVC, MLP, LSTM, GRU, temporal ResNet, Transformer; dummy + logreg baselines on every run |
| backtest | `backtest.py`, `rebacktest.py` | snapshot-driven taker: latency, depth walking, partial fills, fees, funding, target/stop/time exits, market vs exact exit fills, `entry_book` = next/asof; re-backtest without retraining |
| tracking | `store.py`, `report.py`, `server.py`, `worker.py` | jobs, experiments, presets, test-set access log, HTML reports, footprint chart |

* **Size:** ~7.5k lines in `hftlab/`, 1.5k lines of tests (synthetic data; 123 passed at the last
  recorded run, 2026-11-09). 22 prepared datasets in `lab/prepared/datasets/`.
* **Features added during the study:**
  * `deep_book` (11-05) and the `orderflow` group (POC / VA / HVN / LVN, footprint imbalance, CVD
    divergence; 11-09), with the footprint chart in the UI (11-10)
  * bracket label (11-05), `class_weight` for torch models (11-05), `exit_fill=exact` (11-06),
    `exit_fill=limit` + `fees.maker_bps` (11-10: market entry, maker limit take-profit, taker stop / time exit; new default)
  * BTC / SOL instruments and free `target_bps` (11-05 / 11-09)
  * `drop_features` (11-09)
  * `entry_book=next`, the leak fix (11-09)
* **Leakage controls:** received-time clock; causal features (unit-tested by perturbing the future);
  train-only preprocessing; purging; a test-access counter; fresh-book entry reference.

---

## 4. Evaluation lessons (how to judge a model here)

1. **Barrier-label AUC is mostly volatility.** `rv_bps_w600` alone gives AUC 0.751 for the fall label and
   0.753 for the rise label. Volatility explains about 0.12 of the AUC.
2. **Use direction metrics instead:**
   * direction AUC on one-sided rows (TP vs SL, timeouts excluded)
   * IC against a strategy-free forward return from a **fresh** book
   * gross bps per trade against a **random-direction control** at the same entry times
3. **The stale-book trap.** On a 5 s grid the book is a median 2.7 s old. Any trade feature then "sees"
   the next mid. Measure the reference price from the first snapshot after the decision plus latency.
4. **Single holdouts mislead.** The 6-week crypto holdout gave a 1200 s IC of ~0.046 for BTC. The
   9-month walk-forward average is 0.023. Validation windows used repeatedly (up to 26 times here)
   become optimistic.
5. **Break-even arithmetic.** For a symmetric bracket the break-even P(tp | resolved) is
   (d + RT cost) / 2d: 68% at d = 5 bps and 56% at 15 bps on SP500. The models deliver 41–49%.

---

## 5. Lab experiments (from `lab/hftlab.sqlite`, 2026-11-04 → 11-09)

| instrument | runs | models | targets / horizons | val AUC | val net > 0 | test net > 0 |
|---|---|---|---|---|---|---|
| xyz:SP500 | 72 | LSTM ×41 (11 rise), LightGBM ×13, XGBoost ×13 (10 both), Attention ×5, ResNet ×1 | 5–25 bps, 300–600 s (look-back 300–1200 s) | 0.67–0.92 | **0** | 1 (2 trades, +$2.9) |
| BTC | 3 | LSTM | 15–30 bps, 300–1200 s | 0.65–0.85 | **0** | 0 |
| SOL | 5 | LightGBM (4 both) | 15–20 bps, 900–1200 s | 0.65–0.68 | **0** | 0 |

Representative holdout results:

| run | setup | trades | gross bps/trade | net bps/trade | note |
|---|---|---|---|---|---|
| 11-04 rolling LGB/XGB ×8 | SP500 fall, 15–25 bps, 300/600 s | 15–3.6k | < 0 | −2.1 to −2.5 | logreg ≈ trees; persistence baseline ≈ model in top 1% |
| 95d92b + 6 siblings | SP500 LSTM walk-forward, 5–8 bps | 0.5–1.3k | +0.4 to +0.66 | −1.1 to −1.4 | only positive-gross family; rolling re-test (6ce6db, e4973a) gross −0.08 / −0.17 |
| 826d50 | SP500 XGB both, 5 bps / 600 s, stop 1× | 11,021 | +0.51 | −1.29 | hit rate 55% vs break-even 68% |
| f4b1f9 / ebdf1d / 694581 | BTC LSTM, 15–30 bps | 15–23k | < 0 | large negative | 9 bps round-trip fee |
| 32e788 | SOL LGB both, 20 bps / 1200 s | 4,187 | +2.17 | −6.82 | gross = stale-book artifact |
| bab7ff (leak fixed) | same, `entry_book=next` | 1,248 | +0.12 | −8.9 | random direction −0.28; direction AUC 0.510 |

---

## 6. Hypotheses tested, and verdicts

Each row is a suspected cause of the losses. Every one was rejected except the stale-book leak. The leak
was real, but it inflated results rather than hiding edge.

| suspected cause | test | result | verdict |
|---|---|---|---|
| Touch label rewards volatility, not direction | bracket label; `label_bracket_vs_touch.py`, `target_scan_bracket.py` | 0.4–3% of touch positives were stop-first; P(tp \| resolved) 41–49% at every d and H | label is not the cause |
| Backtest / pipeline bug | oracle signals (`oracle_signals.py`, `oracle_precision.py`, `oracle_step.py`, `oracle_positions.py`) | perfect score → +3.6 bps/trade, 99% win; break-even row precision ~60% (1 position) / ~40% (10 positions); models 35–48% | pipeline fine; signal missing |
| Exit fill pricing too pessimistic | `exit_fill=exact`, re-backtest of all 55 runs | summed val net −162.4k → −162.0k; 0 profitable | not the cause |
| Taker fee charged on the take-profit leg | `exit_fill=limit` (maker take-profit), re-backtest of all 80 runs (§9.5) | per-trade median change −0.04 (SP500) / +0.02 (BTC) / −0.41 bps (SOL); 0/77 val runs profitable | not the cause |
| Missing stop / wrong exits | stop 0.5 / 1.0 / 1.5 / none, 2× target, hold H, 60 s exit | every variant gross ≤ 0 (SP500) | not the cause |
| Position limit / cooldown | fixed the max_positions bug; 3 and 10 positions | extra trades at the same −2.0 bps | not the cause |
| Class imbalance | `class_weight` A/B (LSTM); LGB unweighted | AUC +0.01, PnL worse | not the cause |
| Too many features / overfit | `feature_dim_curve.py` (k = 3..257, +1000 noise columns); dropped 136 zero-split features | AUC flat for k ≥ 5; robust to noise | not the cause |
| Model family | 9 families + baselines; earlier 12-model zoo | AUC spread 0.01–0.05; logreg ≈ trees; ridge ≈ LGB | not the bottleneck |
| Hyperparameters / capacity | `lgb_fix_test.py`, `capacity_sweep.py`; 3 vs 31 leaves vs ridge | ±0.01 IC / AUC | not the cause |
| Volatility masking direction | vol-scaled target, direction model, permutation importance (LGB + LSTM) | vol ≈ 0.12 of AUC; direction AUC 0.53–0.54 | **confirmed: AUC = volatility** |
| More instruments / bigger moves | BTC, SOL (moves 3–4× SP500) | fees grow 5×; worse | no |
| Longer bracket horizons | H 900 / 1200 s | P(tp \| resolved) unchanged (46%) | no |
| Order flow / footprint / volume profile | `orderflow` group (117 features), leak-free A/B | redundant with book imbalance; long-horizon features flip sign dev → holdout | no incremental skill |
| BTC lead for SOL | 13 causal BTC trade features | gain 14% at 10 s → 0 by 300 s | lead lasts seconds |
| Not enough training data | `more_data_test.py`: 2× history, pooled 3 coins (4.6M rows), SP500 + Apr–Jun; 105 configs (§7.2) | IC +0.01–0.02 at 300–1200 s; 0/105 net-positive | not the cause |
| Skill is a single-holdout fluke / unstable | `rolling_pooled_test.py`: 9 monthly walk-forward blocks (§7.3) | IC > 0 in 9/9 months at 60 / 300 s; 1/81 cells net-positive | skill real and stable, but too small |
| Taker execution wastes the edge | `maker_sim.py`: passive entries on the walk-forward signals, 324 configs (§9.4) | filled signals ~2 bps worse than average (adverse selection); optimistic upper bound −1.6 to −3.0 bps | maker entry doesn't help |
| **Stale-book leak** | `entry_book=next`, fresh-book labels | 86% of SOL entries filled on the stale snapshot (+2.58 bps); fresh fills −0.35 bps | **real artifact, fixed** |

---

## 7. Where the real signal is (leak-free measurements)

All results in this section use a strategy-free label: the vol-scaled forward mid return, measured from
the first raw snapshot ≥ t + 500 ms, over H. Trades are taker trades: one position at a time,
side = sign(prediction), cost = spread + 2 × fee.

### 7.1 Single chronological split (60/20/20, 2026-11-09)

| horizon | SP500 holdout IC | SP500 dir AUC | SOL dir AUC | best gross (top 0.5–1%) | taker round trip |
|---|---|---|---|---|---|
| 10 s | — | — | 0.600 | SOL +1.1 bps | SOL 9 bps |
| 30 s | +0.113 | 0.589 | 0.571 | SP500 +0.22, SOL +0.8 | SP500 1.8 bps |
| 60 s | +0.094 | 0.573 | 0.547 | SP500 +0.27, SOL +1.1–1.9 | |
| 300 s | +0.049 | 0.540 | 0.523 | SP500 +0.57 (68% hit) | |
| 1200 s | +0.005 | 0.503 | 0.515 | noise | |

The skill comes from **book imbalance** (OBI, micro-price) and recent trade flow. At 30 s it holds on 100%
of days. The same pattern appeared in every earlier dataset (Binance perps, Tardis, IEX): |IC| 0.05–0.13
at 10–60 s, on moves of 0.4–1 bps.

### 7.2 More-data test (2026-11-10, `experiments/more_data_test.py`, `results/more_data/`)

The question: did the missing skill at 300–1200 s come from too little training data?
* Same label and fixed windows as §7.1: crypto holdout 2026-09-23..11-04, SP500 holdout 2026-10-06..11-02.
* 15 s decision grid.
* Arms:
  * **A** SOL, original history (683k rows)
  * **B** each coin's own long history from 2025-09-29 (~1.55M rows)
  * **C** pooled BTC + ETH + SOL (4.6M rows)
  * **D** SP500 from 06-22 vs from 04-09
* Models: LGB 31 leaves, LGB 3 leaves, ridge, each on all 277 features and on a "stable" set without the
  16 cadence-sensitive features. 105 configurations in total.
* The table shows the best-**dev** configuration per cell, with the daily-IC t-stat in brackets.

| target | H | A orig | B long | C pooled | top-2% gross bps (best arm) | round-trip cost |
|---|---|---|---|---|---|---|
| SOL | 60 s | .059 (10.3) | .060 (10.5) | .069 (11.8) | +1.0 | 9 |
| SOL | 300 s | .013 (1.6) | .021 (3.2) | .037 (6.3) | +1.5 | 9 |
| SOL | 1200 s | .001 (−0.6) | .013 (0.8) | .017 (1.2) | +2.7 ± 1.8 | 9 |
| BTC | 60 s | — | .107 (11.2) | .106 (11.0) | +0.7 | 9 |
| BTC | 300 s | — | .053 (9.5) | .055 (8.5) | +0.8 | 9 |
| BTC | 1200 s | — | .046 (4.7) | .048 (4.3) | +1.3 ± 0.6 | 9 |
| ETH | 60 s | — | .074 (8.5) | .076 (8.9) | +0.7 | 9 |
| ETH | 300 s | — | .040 (7.1) | .054 (8.4) | +1.2 | 9 |
| ETH | 1200 s | — | .041 (3.3) | .048 (3.4) | +2.0 ± 1.2 | 9 |
| SP500 | 60 s | .093 (7.2) | .096 (7.4) | — | +0.22 | 1.8 |
| SP500 | 300 s | .050 (4.1) | .061 (4.8) | — | +0.41 | 1.8 |
| SP500 | 1200 s | −.005 (0.6) | .014 (1.0) | — | +0.01 | 1.8 |

* **0 of 105 configurations are net-positive** at the top-2% or top-0.5% threshold. Best net: crypto
  −3.2 bps/trade (53 overlapping trades), SP500 −1.4.
* More data helps only at the longer horizons (SOL 300 s IC roughly ×3; 1200 s from 0 to ~.015). At
  60 s the IC is saturated.
* Pooling three coins ≈ each coin's own long history. Model size and the stable feature subset are
  within noise.

### 7.3 Nine-month pooled walk-forward (2026-11-10, `experiments/rolling_pooled_test.py`, `results/rolling_pooled/`)

The question: is the §7.2 skill stable over time, or a property of one 6-week holdout?
* One pooled BTC + ETH + SOL LightGBM per (month, H).
* Expanding training window from 2025-09-29; the last 28 days before each block are used for early
  stopping only, with purging.
* 9 test blocks: 2026-01, 02, 04-08..04-30, 05, 06, 07, 08, 09, 10..11-04. March is missing (provider gap).
* Training size grows from 1.1M to 5.0M rows.
* The trade threshold is the dev-quantile of |prediction| per symbol. Trades from all months are pooled.

| H | coin | OOS IC | months IC > 0 | t (across months) | top-0.5% trades | gross bps | net bps | top-2% gross | top-2% net |
|---|---|---|---|---|---|---|---|---|---|
| 60 s | BTC | +.082 | 9/9 | 7.5 | 8,152 | +0.57 | −8.57 | +0.56 | −8.58 |
| 60 s | ETH | +.064 | 9/9 | 8.2 | 7,534 | +0.62 | −8.85 | +0.59 | −8.87 |
| 60 s | SOL | +.045 | 9/9 | 6.5 | 14,809 | +0.52 | −8.72 | +0.49 | −8.79 |
| 300 s | BTC | +.042 | 9/9 | 8.5 | 2,878 | +0.65 | −8.49 | +0.56 | −8.58 |
| 300 s | ETH | +.038 | 9/9 | 12.2 | 2,316 | +0.81 | −8.67 | +0.57 | −8.90 |
| 300 s | SOL | +.025 | 9/9 | 13.2 | 3,441 | +0.37 | −8.86 | +0.50 | −8.80 |
| 1200 s | BTC | +.023 | 8/9 | 3.4 | 1,282 | +1.43 | −7.72 | +0.95 | −8.20 |
| 1200 s | ETH | +.020 | 8/9 | 3.9 | 1,146 | +0.88 | −8.57 | +0.37 | −9.10 |
| 1200 s | SOL | +.005 | 6/9 | 1.0 | 1,106 | +1.19 | −8.39 | +0.66 | −8.81 |

Findings:

* **The direction skill is real and persistent.** At 60 s and 300 s it is positive in every month for
  every coin. That rules out a lucky holdout.
* **It decays with horizon.** IC goes 0.045–0.082 → 0.025–0.042 → 0.005–0.023. At 1200 s, early
  stopping keeps a median of 5 trees, so little is learnable. The 1200 s ICs from §7.2 (~.045) were
  about 2× the 9-month average: the Sep–Nov holdout was a favourable period.
* **Gross edge per trade does not grow with horizon.** It stays ≈ +0.4 to +1.4 bps at every H. Larger
  moves at long H are cancelled by lower IC.
* **Economics:** at every H the net loss is about 8.5 bps per trade, i.e. almost the whole 9 bps round
  trip. To break even, the edge would need to be 6–20× larger. Only 1 of 81 month × coin × H cells is
  net-positive (BTC, June, 1200 s: 11 trades, +8.5 bps), which is consistent with chance.

### 7.4 The core mismatch

* The horizons that have direction skill (10–300 s) have predictable moves of 0.2–1.5 bps.
* The horizons whose moves cover fees (SOL median excursion 14 bps at 20 min; BTC median |return|
  10 bps at 20 min) have IC ≈ 0.005–0.02 from microstructure features.
* No combination of horizon, threshold, model or data volume tested here bridges that gap for a taker.

---

## 8. Earlier work (context, pre-hftlab)

| phase | data | finding |
|---|---|---|
| Original repo (SGX A50) | 1 day | all edge = label leak from the unpurged training tail |
| Binance SPY/QQQ perps | 144–208 days | AUC 0.68–0.85; 0/40, 0/180 and 0/216 configs profitable; the model picks high-vol minutes |
| IEX DEEP (SPY/QQQ) | 1 day | skill only ≤ 10 s; IEX quote unsuitable as a price reference |
| xyz:SP500 standalone | 205 days | AUC 0.83–0.89 = time + vol baseline; direction AUC 0.52–0.55 |

hftlab reproduced the same conclusion on cleaner infrastructure, with proper purging, more instruments,
longer history and walk-forward stability checks.

---

## 9. Conclusions and next steps

### 9.1 Final conclusions

1. **Taker strategies at 1–20 min horizons on L2 / trade features are not viable on Hyperliquid at
   tier-0 fees.** This holds across 4 data sources, 4 instruments, ~10 model families, every label,
   exit and imbalance variant, 2–3× more data, and 9 months of walk-forward. More tuning of this setup
   will not change the result.
2. **Microstructure carries a genuine, stable direction signal** (IC 0.04–0.11 at 60 s, positive every
   month). It is worth about 0.5 bps per trade, a tenth of what a crypto taker needs.
3. **AUC is the wrong success metric.** Judge by direction AUC, fresh-book IC, walk-forward stability and
   gross bps against a random-direction control.
4. **Data limit:** the books are 5 s snapshots. That causes leaks and is too coarse for sub-minute
   execution research.

### 9.2 Should we go "more HFT" (shorter horizons)?

**No.**

* **Taker:** shorter horizons have more IC but even smaller moves. Gross stays ≤ 1.5 bps against
  1.8–9 bps of fees.
* **Maker / market making** is the only HFT form that could use a 0.5 bps signal. The fee arithmetic
  fails at the fees available to us:

| instrument | median L1 spread | maker fee / side (tier 0) | full spread − 2 × maker fee, before adverse selection |
|---|---|---|---|
| xyz:SP500 | 0.13 bps | ~0.15–0.3 bps | **−0.2 to −0.5 bps** |
| SOL | 0.84 bps | 1.5 bps | **−2.2 bps** |
| BTC | 0.12 bps | 1.5 bps | **−2.9 bps** |

  A market maker that captures the full spread on every round trip, with zero adverse selection, still
  loses at tier-0 maker fees. Making it pay requires ≥ $500M of 14-day volume (0 maker fee) or > 0.5% of
  exchange maker volume (rebates), plus co-located sub-100 ms infrastructure, a full-rate book feed and
  inventory risk management. That is a separate business, not the next step of this project.
* A trade-tape maker-entry simulation on the walk-forward predictions confirms this (§9.4). Passive
  fills are adversely selected by ~2 bps. Even the optimistic upper bound (front of queue, maker fees
  on both legs) loses 1.6–3.0 bps per trade.

### 9.3 Recommended next steps

1. **Done:** more-data test (§7.2), 9-month walk-forward (§7.3) and maker-entry simulation (§9.4). Lack
   of data, instability and taker-only execution are all ruled out as the reason for the losses.
2. **Change the problem, not the model.**
   * **Horizon 1 h to 1 d.** SOL / BTC moves there are tens to hundreds of bps, so a 9 bps round trip
     becomes a ~5–10% drag instead of > 100%.
   * **New information.** Funding rate and its changes, mark vs oracle basis, OI changes with price sign,
     cross-asset leads (BTC → alts, SP500 perp vs cash session / futures), liquidation flow, calendar and
     session effects. Microstructure features can stay in as context; they won't carry a strategy.
   * **Pooled multi-asset training from the start.** Pooling matched or beat single-coin models. Add
     more coins: Hyperliquid has many perps, and cryptohftdata history starts 2025-09-29.
   * **Reuse hftlab.** Cache layers, purged splits, the rolling retrain, direction diagnostics and the
     random-direction control all transfer. Labels and backtest need an hourly-bar mode. Funding matters
     at multi-hour holds and is already modelled.
   * **Discipline.** Keep one untouched final holdout (e.g. the last 2 months, scored once at the end),
     judge by walk-forward stability, and compare against a random-direction control.
3. **Only revisit HFT if the fee situation changes.** That means a ≥ $100M / 14-day volume tier or
   rebates. In that case, first restart the recorder at full rate (unthinned `l2Book` + `trades`,
   auto-restart), collect 4–8 weeks, and build a queue-aware maker backtest.

### 9.4 Maker-entry simulation (2026-11-10, `experiments/maker_sim.py`, `results/maker_sim/`)

The question: can passive (limit-order) entries make the §7.3 signal pay where taker entries cannot?
The test reused the 9-month walk-forward predictions, with no retraining.
* **Signals:** top 2% or 0.5% of |prediction|; one position per coin.
* **Entry:** a limit order at the best bid (long) or best ask (short) of the fresh snapshot, or 1 or 3 bps
  behind it, for 5, 30 or 120 s.
* **Fill rules** (queue position is unknown in this data):
  * *conservative:* filled only if a trade prints strictly through the limit
  * *optimistic:* filled if a trade prints at the limit, i.e. front of the queue
* **Exit:** time exit at fill + H, either taker (cross the spread, 4.5 bps) or "maker-both" (exit at mid
  with a 1.5 bps maker fee; an upper bound).
* 324 configurations in total.

Results at a 30 s wait and 0 bps offset (all three coins similar):

| fill rule | fill rate | signal return, all signals | signal return, filled only | net, maker in / taker out | net, maker both (upper bound) |
|---|---|---|---|---|---|
| conservative (trade through) | 10–37% | +0.4 to +1.3 bps | **−0.5 to −2.1 bps** | −5.9 to −8.0 | −2.9 to −4.8 |
| optimistic (at touch) | 70–91% | +0.4 to +1.8 bps | −0.2 to +1.4 bps | −4.7 to −6.2 | −1.6 to −3.0 |

* **Adverse selection eats the signal.** With the conservative rule, the signals that actually fill
  earn ~2 bps less than the average signal. Limit orders get filled mostly when the price is moving
  against them. Posting further back makes it worse: the gap is −2.0 bps at 0 bps offset, −2.6 at 1,
  and −4.3 at 3.
* Even the optimistic upper bound (front of queue, maker fees on both legs, exit at mid) loses
  1.6–3.0 bps per trade at every horizon.
* 6 of 324 cells are positive. All six use a 3 bps offset with a 5 s wait (fill rate ≤ 1%, 100–270
  trades; best ETH 1200 s +3.5 ± 2.5 bps). Each is ≤ 1.4 standard errors from zero, out of 324 tries:
  noise from multiple testing, not an edge.
* **Verdict:** maker entries do not rescue the signal at tier-0 fees. This confirms the fee arithmetic
  in §9.2 with an execution simulation.

### 9.5 Limit take-profit with maker fee (2026-11-10, `experiments/rebacktest_limit_all.py`, `results/rebacktest_limit_all.csv`)

The question: until now every leg paid the taker fee, but the natural way to trade the bracket is a market entry
and a resting limit order at the target. Does charging the maker fee there change the verdict?

* **New backtest mode `exit_fill = limit`** (now the default for new runs):
  * the entry is a taker market order, as before;
  * the take-profit rests as a limit order at the target price from entry fill + exit latency, and fills at exactly
    the target when a snapshot's executable price is *through* it (touching is not a fill);
  * it pays the maker fee, 1.5 bps for BTC / ETH / SOL and 0.3 bps for xyz:SP500 (derived from the docs, upper end);
  * stops and time exits stay taker market orders.
  * Old runs re-backtest unchanged: stored configs without the new fields read as `market` with maker = taker.
* **Variants**, all re-run from the saved predictions (80 runs; 78 with trades):
  * `market` — as run;
  * `limit_taker` — limit fill price with the taker fee kept, which isolates the fill-price effect;
  * `limit` — limit fill price with the maker fee.

Median per-run net bps per trade (validation):

| instrument | runs | market | limit, taker fee | limit, maker fee | fill-price effect | fee effect | total | runs where limit > market |
|---|---|---|---|---|---|---|---|---|
| xyz:SP500 | 69 | −1.82 | −2.01 | −1.85 | −0.26 | +0.19 | **−0.04** | 4 / 69 |
| BTC | 3 | −8.36 | −9.00 | −8.34 | −0.60 | +0.62 | **+0.02** | 2 / 3 |
| SOL | 5 | −5.83 | −7.88 | −6.24 | −2.05 | +1.64 | **−0.41** | 0 / 5 |

Summed val net: SP500 −82.9k → −83.8k, BTC −115.7k → −114.1k, SOL −12.0k → −13.1k USD. Test partitions are the
same within ±0.1 bps. **0 validation runs are profitable under any variant.** About 29% of trades exit at the target.

* **Why the maker fee does not help.** The fee saving is real: 3 bps per target exit on crypto, about 0.6 on
  SP500. But a market target exit in this backtest fills *past* the target. Snapshots are ~5 s apart, so by the
  time one shows the price through the target, it has usually moved further. The mean overshoot is 0.9–1.2 bps
  (SP500), 2–3 bps (BTC) and 3.6–4.6 bps (SOL). A limit order fills at exactly the target and gives that up.
  The two effects cancel.
* **Caveat — the market overshoot is partly optimistic.** It is measured on 5 s snapshots. A real market order
  sent the moment the target is crossed would fill near the target, not 4 bps past it. That makes the
  `market` rows somewhat flattering, and the honest comparison sits between `limit` and `market`. Neither is
  close to zero: the best limit run is −0.89 bps per trade (SP500).
* **Verdict:** the fee on the take-profit leg was never the problem. Most of the cost sits in time exits (~50% of
  trades) and stops (~23%), and those must be taker orders. `limit` is the default because it is the realistic
  execution, not because it improves results.

---

## 10. Housekeeping and known tool issues

* **Local data and outputs.** `.gitignore` excludes `lab/`, `.venv/`, `data/cryptohftdata/`, and `results/`.
* **Downloader credentials.** Set the `CRYPTOHFTDATA_API_KEY` environment variable before requesting
  data from CryptoHFTData.
* Tool quirks:
  * `side=both` silently ignores `threshold_mode=val_max_net`.
  * The `score` column in `trades_*.parquet` is a constant 1.0 for `side=both`; join
    `predictions.parquet` on `signal_t` instead.
  * Rolling mode silently swaps `val_max_net` for the top quantile.
  * Re-backtest cost is ~80% book parquet reloading (the LRU cache holds only 8 windows).
* Test windows of the lab runs have been scored up to 26 times. Treat them as development data.

---

## 11. Artefact index

* Lab runs: `lab/runs/exp_*` (80), DB `lab/hftlab.sqlite`, logs `lab/logs/`.
* Diagnostic outputs in `results/`:
  * `feature_importance*/`, `feature_dim/`, `lgb_fix_test/`, `capacity_sweep/`
  * `fwd_return_test/`, `direction_horizon_leakfree/`, `orderflow_ab/`
  * `more_data/`, `rolling_pooled/` (blocks.csv, summary.csv, preds_H*.parquet), `maker_sim/`
  * `rebacktest_exact_all.csv`, `rebacktest_limit_all.csv`, `footprint/`, `tmp/move_stats_compare*.csv`, `tmp/move_excursion_SOL*.csv`
* Scripts in `experiments/`:
  * oracles: `oracle_*`
  * label and target scans: `target_scan_bracket`, `balance_target_scan*`
  * exits: `exit_and_position_check`
  * features and models: `feature_dim_curve`, `feature_importance*`, `lgb_fix_test`, `capacity_sweep`
  * leak-free labels: `fwd_return_test`, `direction_horizon_test`, `orderflow_ab_test`
  * data and stability: `more_data_test`, `prep_more_data`, `rolling_pooled_test`
  * execution: `maker_sim`, `rebacktest_exact_all`, `rebacktest_limit_all`
  * market statistics: `move_excursion`, `move_stats_compare`
