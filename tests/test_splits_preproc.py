import numpy as np

from hftlab.config import SplitConfig
from hftlab.models import Preprocessor
from hftlab.splits import assign, boundaries, walk_forward

DAY = 86_400_000


def test_chronological_and_purged():
    cfg = SplitConfig(train_frac=0.6, val_frac=0.2, embargo_s=60)
    parts = boundaries(0, 10 * DAY, cfg)
    assert [p.name for p in parts] == ["train", "val", "test"]
    assert parts[0].end == parts[1].start and parts[1].end == parts[2].start
    t = np.arange(0, 10 * DAY, 5000)
    H = 300_000
    lab, purged = assign(t, parts, H, 60_000)
    tr, va, te = t[lab == "train"], t[lab == "val"], t[lab == "test"]
    assert tr.max() < va.min() < va.max() < te.min()            # chronological, no shuffling
    assert (tr + H + 60_000 <= parts[1].start).all()            # train labels never reach val
    assert (va + H + 60_000 <= parts[2].start).all()            # val labels never reach test
    assert purged["train"] == int(((t > parts[1].start - H - 60_000) & (t < parts[1].start)).sum())
    assert purged["test"] == 0


def test_day_alignment():
    parts = boundaries(0, 10 * DAY, SplitConfig(train_frac=0.62, val_frac=0.2))
    assert parts[1].start % DAY == 0 and parts[2].start % DAY == 0


def test_walk_forward_never_touches_test():
    cfg = SplitConfig(wf_folds=3, embargo_s=0)
    parts = boundaries(0, 10 * DAY, cfg)
    t = np.arange(0, 10 * DAY, 60_000)
    for f in walk_forward(t, parts, cfg, 300_000, 0):
        assert (t[f["val_idx"]] + 300_000 <= parts[2].start).all()
        assert t[f["train_idx"]].max() + 300_000 <= t[f["val_idx"]].min()


def test_preprocessing_fitted_on_train_only():
    rng = np.random.default_rng(0)
    Xtr = rng.normal(0, 1, (1000, 3))
    Xte = rng.normal(100, 50, (500, 3))        # very different held-out distribution
    p = Preprocessor().fit(Xtr)
    assert np.allclose(p.mu, Xtr.mean(0)) and np.allclose(p.sd, Xtr.std(0))
    Xtr2 = Xtr.copy()
    Xtr2[0, 0] = np.nan
    p2 = Preprocessor().fit(Xtr2)
    z = p2.transform(np.array([[np.nan, 0, 0]]))
    assert np.isfinite(z).all()                # imputed with the TRAIN median
    assert abs(p2.med[0] - np.nanmedian(Xtr2[:, 0])) < 1e-12
    # fitting is unaffected by test data
    p3 = Preprocessor().fit(Xtr)
    p3.transform(Xte)
    assert np.allclose(p3.mu, p.mu)
