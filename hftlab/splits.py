"""Chronological splits with purging and embargo.

Partitions are half-open time intervals [start, end). A sample at decision time t has a label
interval (t, t + H]. A TRAINING sample is purged if its label interval reaches into any later
held-out interval, i.e. if t + H + embargo > start_of_next_partition. The same rule is applied to
validation samples relative to the test boundary, so no label used for model selection observes the
test period. Samples inside a partition are never removed for being near the PREVIOUS boundary:
causal features may legitimately use past context that was available live (documented in README);
only learned preprocessing is restricted to the training partition.

Walk-forward (optional): folds over train+validation only; the test interval is never touched.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import SplitConfig


@dataclass
class Partition:
    name: str
    start: int
    end: int

    def as_dict(self):
        return {"name": self.name, "start_ms": self.start, "end_ms": self.end,
                "start": pd.Timestamp(self.start, unit="ms", tz="UTC").isoformat(),
                "end": pd.Timestamp(self.end, unit="ms", tz="UTC").isoformat()}


def _snap_day(ms: int) -> int:
    d = pd.Timestamp(ms, unit="ms", tz="UTC")
    lo = d.normalize()
    hi = lo + pd.Timedelta(days=1)
    return int((lo if (d - lo) <= (hi - d) else hi).value // 10**6)


def boundaries(t0: int, t1: int, cfg: SplitConfig) -> list[Partition]:
    span = t1 - t0
    b1 = t0 + int(span * cfg.train_frac)
    b2 = t0 + int(span * (cfg.train_frac + cfg.val_frac))
    if cfg.align_to_days and span >= 5 * 86_400_000:
        b1, b2 = _snap_day(b1), _snap_day(b2)
        if not (t0 < b1 < b2 < t1):
            b1 = t0 + int(span * cfg.train_frac)
            b2 = t0 + int(span * (cfg.train_frac + cfg.val_frac))
    return [Partition("train", t0, b1), Partition("val", b1, b2), Partition("test", b2, t1)]


def assign(t: np.ndarray, parts: list[Partition], horizon_ms: int, embargo_ms: int) -> tuple[np.ndarray, dict]:
    """Return array of partition names ('' = purged/unused) and purge counts."""
    t = np.asarray(t, np.int64)
    out = np.full(len(t), "", dtype=object)
    purged = {}
    for i, p in enumerate(parts):
        m = (t >= p.start) & (t < p.end)
        if i + 1 < len(parts):
            nxt = parts[i + 1].start
            pm = m & (t + horizon_ms + embargo_ms > nxt)
            purged[p.name] = int(pm.sum())
            m &= ~pm
        else:
            purged[p.name] = 0
        out[m] = p.name
    return out, purged


def walk_forward(t: np.ndarray, parts: list[Partition], cfg: SplitConfig, horizon_ms: int, embargo_ms: int) -> list[dict]:
    """Folds inside [train.start, val.end): returns list of {train_idx, val_idx, interval}."""
    t = np.asarray(t, np.int64)
    s, e = parts[0].start, parts[1].end
    edges = np.linspace(s, e, cfg.wf_folds + 2).astype(np.int64)
    folds = []
    for k in range(1, cfg.wf_folds + 1):
        tr_lo = s if cfg.wf_scheme == "expanding" else edges[k - 1]
        tr_hi, va_lo, va_hi = edges[k], edges[k], edges[k + 1]
        tr = np.flatnonzero((t >= tr_lo) & (t < tr_hi) & (t + horizon_ms + embargo_ms <= va_lo))
        # validation labels may look into later train/val time but never into the test partition
        va = np.flatnonzero((t >= va_lo) & (t < va_hi) & (t + horizon_ms + embargo_ms <= parts[1].end))
        folds.append({"fold": k, "train_idx": tr, "val_idx": va,
                      "interval": [int(tr_lo), int(tr_hi), int(va_lo), int(va_hi)]})
    return folds


# ---------------------------------------------------------------------------------------------
# Rolling-window retraining (the original repo's scheme, made valid)
#
# Original repo (model_fitting.ipynb): train on the last 1800 s, test the next 10 s, step 10 s,
# refit every step, labels look 600 s ahead, GridSearchCV(cv=5) KFold inside the window.
# Problems found in the earlier analysis and how this implementation fixes them:
#   1. no purge between train labels and the test block  -> every training sample must have its
#      label window closed (t + H + embargo <= test start); the gap is enforced, not optional.
#   2. test block (10 s) << label horizon (600 s), 99.4 % overlapping windows -> test blocks are
#      non-overlapping, at least H long (validated), and the window steps by one test block.
#   3. shuffled-free KFold inside the window (validates on the past with a model trained on the
#      future) -> a purged chronological inner validation (last `roll_inner_val_frac` of the window)
#      is used for early stopping, calibration and the threshold; nothing is tuned on the test block.
#   4. per-block metrics (0/1 accuracy, undefined F1) -> all out-of-sample predictions are pooled
#      before computing metrics; per-window metrics are shown only as a stability diagnostic.
#   5. no naive baseline -> dummy prior, logistic regression and a causal "last observable label"
#      persistence baseline are evaluated on the same windows.
# Additional: the last `holdout_frac` of the period is a final holdout segment reported separately
# from the development segment (research selection uses development OOS only); trades never cross a
# test-block boundary; windows are UTC-aligned.
# ---------------------------------------------------------------------------------------------
def rolling_layout(t0: int, t1: int, cfg: SplitConfig, horizon_ms: int, embargo_ms: int) -> tuple[list[dict], int | None]:
    gap = horizon_ms + embargo_ms
    span = t1 - t0
    h0 = None
    if cfg.holdout_frac > 0:
        h0 = t0 + int(span * (1 - cfg.holdout_frac))
        if span >= 5 * 86_400_000:
            h0 = _snap_day(h0)
    step = cfg.roll_test_s * 1000
    first = t0 + cfg.roll_train_s * 1000 + gap
    b = -(-first // step) * step                      # ceil to a UTC-aligned grid of the block length
    edges = []
    while b < t1:
        edges.append(int(b))
        b += step
    if not edges:
        raise ValueError(f"period too short: the first test block would start after the period end "
                         f"(train window {cfg.roll_train_s}s + gap {gap // 1000}s)")
    edges.append(int(t1))
    if len(edges) > 2 and edges[-1] - edges[-2] < horizon_ms:   # final sliver shorter than H -> merge
        edges.pop(-2)
    if h0 is not None and edges[0] < h0 < edges[-1] and h0 not in edges:
        edges = sorted(edges + [int(h0)])
    wins = []
    for k, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        tr_lo = t0 if cfg.roll_scheme == "expanding" else max(t0, lo - gap - cfg.roll_train_s * 1000)
        inner = tr_lo + int((lo - gap - tr_lo) * (1 - cfg.roll_inner_val_frac))
        wins.append({"k": k, "train_lo": int(tr_lo), "inner": int(inner), "test_lo": int(lo), "test_hi": int(hi),
                     "segment": "holdout" if (h0 is not None and lo >= h0) else "dev"})
    return wins, h0


def window_indices(t: np.ndarray, w: dict, horizon_ms: int, embargo_ms: int):
    """(inner_train, inner_val, test) row indices. Every training/validation label window closes before
    the next stage starts (purge + embargo). Test rows: decision time inside the block."""
    g = horizon_ms + embargo_ms
    tr = np.flatnonzero((t >= w["train_lo"]) & (t < w["inner"]) & (t + g <= w["inner"]))
    va = np.flatnonzero((t >= w["inner"]) & (t < w["test_lo"]) & (t + g <= w["test_lo"]))
    te = np.flatnonzero((t >= w["test_lo"]) & (t < w["test_hi"]))
    return tr, va, te


def last_label_scores(t: np.ndarray, y: np.ndarray, horizon_ms: int) -> np.ndarray:
    """Causal persistence baseline: the label of the most recent sample whose window (t_j, t_j + H]
    has fully elapsed by t (t_j + H <= t). 0 where none exists. Requires t sorted."""
    t = np.asarray(t, np.int64)
    assert np.all(np.diff(t) >= 0), "t must be sorted"
    j = np.searchsorted(t + horizon_ms, t, side="right") - 1
    return np.where(j >= 0, np.asarray(y, float)[np.clip(j, 0, None)], 0.0)
