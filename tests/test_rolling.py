"""Rolling-window retraining: the fixes for the original repo's scheme are enforced."""
import numpy as np
import pytest
from pydantic import ValidationError

from hftlab import config as C
from hftlab.config import SplitConfig
from hftlab.splits import last_label_scores, rolling_layout, window_indices

DAY = 86_400_000
H, EMB = 300_000, 60_000


def layout(**kw):
    cfg = SplitConfig(mode="rolling", **({"roll_train_s": 2 * 86400, "roll_test_s": 86400, "holdout_frac": 0.3} | kw))
    return rolling_layout(0, 10 * DAY, cfg, H, EMB), cfg


def test_purge_gap_between_train_and_test():
    (wins, h0), cfg = layout()
    t = np.arange(0, 10 * DAY, 5000)
    for w in wins:
        tr, va, te = window_indices(t, w, H, EMB)
        assert len(tr) and len(va) and len(te)
        assert (t[tr] + H + EMB <= w["inner"]).all()       # train labels close before inner validation
        assert (t[va] + H + EMB <= w["test_lo"]).all()     # inner-val labels close before the test block
        assert t[tr].max() < t[va].min() and t[va].max() < t[te].min()
        assert t[te].min() >= w["test_lo"] and t[te].max() < w["test_hi"]


def test_test_blocks_non_overlapping_and_cover_period():
    (wins, h0), _ = layout()
    for a, b in zip(wins[:-1], wins[1:]):
        assert a["test_hi"] == b["test_lo"]                 # contiguous, no overlap
    assert wins[-1]["test_hi"] == 10 * DAY
    assert all(w["test_hi"] - w["test_lo"] >= H for w in wins)


def test_rolling_window_length_and_expanding():
    (wins, _), cfg = layout()
    gap = H + EMB
    for w in wins:
        assert w["test_lo"] - gap - w["train_lo"] <= cfg.roll_train_s * 1000
    (wins_e, _), _ = layout(roll_scheme="expanding")
    assert all(w["train_lo"] == 0 for w in wins_e)


def test_holdout_segment_is_last_and_aligned():
    (wins, h0), _ = layout()
    assert h0 is not None and h0 % DAY == 0
    segs = [w["segment"] for w in wins]
    assert segs == sorted(segs)                              # all 'dev' before all 'holdout'
    assert all((w["test_lo"] >= h0) == (w["segment"] == "holdout") for w in wins)


def test_test_block_shorter_than_horizon_rejected():
    with pytest.raises(ValidationError, match="must be >= look-ahead"):
        C.ExperimentConfig(dataset=C.DatasetConfig(start="2026-06-01", end="2026-06-10"),
                           label=C.LabelConfig(target_bps=15, horizon_s=600),
                           split=SplitConfig(mode="rolling", roll_test_s=10))


def test_last_label_baseline_is_causal():
    t = np.arange(0, 100_000, 1000)
    y = (np.arange(len(t)) % 7 == 0).astype(int)
    p = last_label_scores(t, y, 10_000)
    for i in range(len(t)):
        done = np.flatnonzero(t + 10_000 <= t[i])
        assert p[i] == (y[done[-1]] if len(done) else 0)


def test_legacy_context_group_maps_to_mark_time():
    cfg = C.DatasetConfig(start="2026-06-01", end="2026-06-02", feature_groups=["book", "context"])
    assert cfg.feature_groups == ["book", "mark", "time"]
