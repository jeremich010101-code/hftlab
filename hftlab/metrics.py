"""Classification metrics with explicit handling of undefined cases (single-class slices, no positives predicted)."""
from __future__ import annotations

import numpy as np
from sklearn import metrics as skm

EPS = 1e-12


def _safe(fn, *a, **k):
    try:
        v = float(fn(*a, **k))
        return v if np.isfinite(v) else None
    except Exception:
        return None


def classification(y: np.ndarray, p: np.ndarray, thr: float, is_probability: bool) -> dict:
    y = np.asarray(y).astype(int)
    p = np.asarray(p, float)
    n = len(y)
    out: dict = {"n": int(n)}
    if n == 0:
        out["undefined"] = "empty slice"
        return out
    pos = int(y.sum())
    thr_a = np.asarray(thr, float)          # scalar, or one threshold per row (rolling windows)
    out.update({"positives": pos, "prevalence": pos / n, "majority_baseline_acc": max(pos, n - pos) / n,
                "threshold": float(np.median(thr_a))})
    if thr_a.ndim:
        out["threshold_range"] = [float(thr_a.min()), float(thr_a.max())]
    pred = (p >= thr_a).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    out["confusion"] = {"tp": tp, "fp": fp, "fn": fn, "tn": tn}
    out["accuracy"] = (tp + tn) / n
    out["predicted_positive_rate"] = (tp + fp) / n
    out["precision"] = tp / (tp + fp) if tp + fp else None           # undefined when nothing is predicted positive
    out["recall"] = tp / (tp + fn) if tp + fn else None              # undefined when the slice has no positives
    tnr = tn / (tn + fp) if tn + fp else None
    out["specificity"] = tnr
    out["balanced_accuracy"] = (out["recall"] + tnr) / 2 if out["recall"] is not None and tnr is not None else None
    pr, rc = out["precision"], out["recall"]
    out["f1"] = (2 * pr * rc / (pr + rc) if (pr + rc) > 0 else 0.0) if pr is not None and rc is not None else None
    single = pos in (0, n)
    out["single_class"] = single
    out["roc_auc"] = None if single else _safe(skm.roc_auc_score, y, p)
    out["pr_auc"] = None if single or pos == 0 else _safe(skm.average_precision_score, y, p)
    if is_probability:
        pc = np.clip(p, 1e-7, 1 - 1e-7)
        out["log_loss"] = float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc)))
        out["brier"] = float(np.mean((p - y) ** 2))
        out["brier_prior"] = float(np.mean((y.mean() - y) ** 2))
    else:
        out["log_loss"] = out["brier"] = None
        out["note"] = "Scores are not calibrated probabilities: log loss / Brier not reported"
    return out


def curves(y, p, n_points=200) -> dict:
    y = np.asarray(y).astype(int)
    p = np.asarray(p, float)
    out = {}
    if len(y) and 0 < y.sum() < len(y):
        fpr, tpr, _ = skm.roc_curve(y, p)
        k = np.linspace(0, len(fpr) - 1, min(n_points, len(fpr))).astype(int)
        out["roc"] = {"fpr": fpr[k].tolist(), "tpr": tpr[k].tolist()}
        pr, rc, _ = skm.precision_recall_curve(y, p)
        k = np.linspace(0, len(pr) - 1, min(n_points, len(pr))).astype(int)
        out["pr"] = {"precision": pr[k].tolist(), "recall": rc[k].tolist()}
    return out


def calibration_table(y, p, bins=10) -> list[dict]:
    """Quantile-binned reliability table (equal-count bins so sparse high-score bins are visible)."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, float)
    if len(y) < bins:
        return []
    qs = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    if len(qs) < 2:
        return []
    idx = np.clip(np.searchsorted(qs, p, side="right") - 1, 0, len(qs) - 2)
    out = []
    for b in range(len(qs) - 1):
        m = idx == b
        if m.any():
            out.append({"bin": b, "mean_score": float(p[m].mean()), "observed_rate": float(y[m].mean()), "n": int(m.sum())})
    return out


def threshold_table(y, p, thresholds=None) -> list[dict]:
    y = np.asarray(y).astype(int)
    p = np.asarray(p, float)
    if thresholds is None:
        thresholds = np.unique(np.quantile(p, [0.5, 0.75, 0.9, 0.95, 0.975, 0.99, 0.995, 0.999])) if len(p) else []
    out = []
    for t in thresholds:
        pred = p >= t
        tp = int((pred & (y == 1)).sum())
        k = int(pred.sum())
        out.append({"threshold": float(t), "signals": k, "signal_rate": k / max(len(p), 1),
                    "precision": tp / k if k else None, "recall": tp / y.sum() if y.sum() else None})
    return out


def by_group(y, p, groups, thr, is_prob) -> list[dict]:
    out = []
    for g in sorted(set(groups)):
        m = groups == g
        c = classification(y[m], p[m], thr[m] if np.ndim(thr) else thr, is_prob)
        out.append({"group": str(g), "n": c["n"], "prevalence": c.get("prevalence"), "roc_auc": c.get("roc_auc"),
                    "pr_auc": c.get("pr_auc"), "precision": c.get("precision"), "recall": c.get("recall"),
                    "signals": c["confusion"]["tp"] + c["confusion"]["fp"] if "confusion" in c else 0})
    return out
