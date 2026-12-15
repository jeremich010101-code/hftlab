"""class_weight option for the PyTorch adapters (MLP; sequence models share the same fit loop)."""
import numpy as np

from hftlab.models import make_adapter, validate_params


def _data(n=3000, seed=0):
    r = np.random.default_rng(seed)
    X = r.normal(size=(n, 5)).astype(np.float32)
    y = (X[:, 0] + 0.5 * r.normal(size=n) > 1.4).astype(int)   # ~10 % positives
    return X, y


def _fit(cw):
    X, y = _data()
    p = validate_params("mlp", {"hidden": "16", "epochs": 8, "patience": 0, "batch_size": 64, "class_weight": cw})
    a = make_adapter("mlp", p, 0, "cpu")
    a.fit(X[:2000], y[:2000], X[2000:], y[2000:], log=lambda *_: None)
    return a, a.predict_score(X[2000:]), y[2000:]


def test_default_is_unweighted_and_calibrated():
    for m in ("mlp", "lstm", "gru", "resnet", "attention"):
        assert validate_params(m, {})["class_weight"] == "none"
    a, s, y = _fit("none")
    assert a.calibrated
    assert abs(s.mean() - y.mean()) < 0.05          # unweighted BCE stays near the base rate


def test_balanced_shifts_scores_and_marks_uncalibrated():
    a0, s0, y = _fit("none")
    a1, s1, _ = _fit("balanced")
    assert not a1.calibrated
    assert s1.mean() > s0.mean() + 0.15              # prior shifted towards 0.5
    assert all("val_aucpr" in h for h in a1.history)
