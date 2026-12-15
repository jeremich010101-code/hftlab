"""Pooled out-of-sample metrics, baselines and a block bootstrap."""
import numpy as np
from sklearn.metrics import (balanced_accuracy_score, matthews_corrcoef, roc_auc_score,
                             average_precision_score, accuracy_score)


def clf_metrics(y, yhat, p=None):
    m = ~np.isnan(y) & ~np.isnan(yhat)
    y, yhat = y[m].astype(int), yhat[m].astype(int)
    out = {'n': int(m.sum()), 'pos_rate': float(y.mean()) if len(y) else np.nan,
           'acc': accuracy_score(y, yhat) if len(y) else np.nan,
           'bal_acc': balanced_accuracy_score(y, yhat) if len(np.unique(y)) > 1 else np.nan,
           'mcc': matthews_corrcoef(y, yhat) if len(np.unique(y)) > 1 else np.nan,
           'pred_pos_rate': float(yhat.mean()) if len(y) else np.nan}
    if p is not None:
        p = p[m]
        ok = len(np.unique(y)) > 1
        out['auc'] = roc_auc_score(y, p) if ok else np.nan
        out['pr_auc'] = average_precision_score(y, p) if ok else np.nan
    return out


def known_label_baseline(y, rows, H):
    """Most recent label that is actually observable at decision time: y[t-H-1]."""
    rows = np.asarray(rows)
    src = rows - H - 1
    out = np.full(len(rows), np.nan)
    ok = src >= 0
    out[ok] = y[src[ok]]
    return out


def leaky_last_label_baseline(y, rows, gap=10):
    """What the original pipeline effectively copies: the last TRAINING label (not yet observable)."""
    rows = np.asarray(rows)
    return y[rows - gap]


def block_bootstrap_ci(values, block, n_boot=2000, seed=0, stat=np.sum):
    """CI of `stat` over a time-ordered series using circular block bootstrap."""
    v = np.asarray(values, dtype=float)
    n = len(v)
    if n == 0:
        return (np.nan, np.nan)
    block = max(1, min(block, n))
    rng = np.random.default_rng(seed)
    k = int(np.ceil(n / block))
    stats = np.empty(n_boot)
    vv = np.r_[v, v]
    for b in range(n_boot):
        s = rng.integers(0, n, k)
        idx = (s[:, None] + np.arange(block)[None, :]).ravel()[:n]
        stats[b] = stat(vv[idx])
    return tuple(np.percentile(stats, [2.5, 97.5]))
