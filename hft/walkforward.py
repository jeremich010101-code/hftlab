"""Walk-forward drivers.

original_rolling : the repo's scheme (30-min rolling train, 5-model GridSearchCV with cv=5,
                   best-CV model predicts the next 10 s, step 10 s). `purge` optionally drops
                   training rows whose label is not yet known at decision time.
purged_walkforward : redesigned scheme (labels known by decision time only, retrain every
                   `retrain` s, predict every second, threshold chosen on an inner purged block).
"""
import warnings

import numpy as np
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.ensemble import (AdaBoostClassifier, ExtraTreesClassifier,
                              GradientBoostingClassifier, RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings('ignore')

# same models/grids as model_fitting.ipynb (AdaBoost renamed for sklearn>=1.4, SVC scaled,
# SVC probability=False since only predict() is used)
ORIG_MODELS = {
    'RF': (RandomForestClassifier(random_state=0),
           {'max_features': [None], 'n_estimators': [10], 'max_depth': [10], 'min_samples_split': [2],
            'criterion': ['entropy'], 'min_samples_leaf': [3]}),
    'ET': (ExtraTreesClassifier(random_state=0),
           {'max_features': [None], 'n_estimators': [10], 'max_depth': [10], 'min_samples_split': [2],
            'criterion': ['entropy'], 'min_samples_leaf': [3]}),
    'Ada': (AdaBoostClassifier(estimator=DecisionTreeClassifier(), n_estimators=10, random_state=0),
            {'estimator__criterion': ['entropy'], 'estimator__max_depth': [None],
             'estimator__min_samples_leaf': [3], 'estimator__min_samples_split': [2]}),
    'GB': (GradientBoostingClassifier(random_state=0),
           {'max_features': [None], 'n_estimators': [10], 'max_depth': [10], 'min_samples_split': [2],
            'min_samples_leaf': [3], 'learning_rate': [0.1], 'subsample': [1.0]}),
    'SVC': (make_pipeline(StandardScaler(), SVC(random_state=0)),
            [{'svc__kernel': ['rbf'], 'svc__gamma': [1e-1], 'svc__C': [1]},
             {'svc__kernel': ['linear'], 'svc__C': [1, 10]}]),
}


def _orig_window(X, y, s, train_len, test_len, H, purge):
    tr_end = s + train_len
    tr_hi = tr_end - H if purge else tr_end          # label of row r needs data up to r+H
    Xtr, ytr = X[s:tr_hi], y[s:tr_hi]
    Xte = X[tr_end:tr_end + test_len]
    if len(np.unique(ytr)) < 2:                      # one-class window: predict that class
        return {'start': s, 'best': 'const', 'cv': 1.0, 'pred': np.full(len(Xte), ytr[0])}
    best, best_cv, best_est = None, -1, None
    for name, (est, grid) in ORIG_MODELS.items():
        try:
            gs = GridSearchCV(clone(est), grid, cv=5, scoring='accuracy', n_jobs=1).fit(Xtr, ytr)
        except ValueError:                           # too few minority samples for 5 folds
            continue
        if gs.best_score_ > best_cv:
            best, best_cv, best_est = name, gs.best_score_, gs.best_estimator_
    if best_est is None:
        maj = float(np.round(ytr.mean()))
        return {'start': s, 'best': 'const', 'cv': np.nan, 'pred': np.full(len(Xte), maj)}
    return {'start': s, 'best': best, 'cv': best_cv, 'pred': best_est.predict(Xte)}


def original_rolling(X, y, H, train_len=1800, test_len=10, purge=False, n_jobs=-1, start=0):
    """Returns list of dicts; decision row for window w is start+train_len+test_len-1 (the
    original PnL used the LAST prediction of each 10 s test window)."""
    X = np.asarray(X, dtype=np.float32)
    valid = ~np.isnan(y)
    last = np.flatnonzero(valid)[-1]
    starts = range(start, last - train_len - test_len + 2, test_len)
    res = Parallel(n_jobs=n_jobs, batch_size=4)(
        delayed(_orig_window)(X, y, s, train_len, test_len, H, purge) for s in starts)
    for r in res:
        r['rows'] = np.arange(r['start'] + train_len, r['start'] + train_len + len(r['pred']))
    return res


# ----------------------------------------------------------------------------------------
def default_models():
    import lightgbm as lgb
    return {
        'logit': make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight='balanced',
                                                                    max_iter=2000)),
        'lgbm': lgb.LGBMClassifier(n_estimators=200, learning_rate=0.03, num_leaves=15,
                                   min_child_samples=100, subsample=0.8, subsample_freq=1,
                                   colsample_bytree=0.7, reg_lambda=5.0, class_weight='balanced',
                                   verbose=-1, n_jobs=4),
    }


def purged_walkforward(X, y, H, model, retrain=300, warmup=3600, train_len=None, val_frac=0.25,
                       min_train=600):
    """Expanding (or rolling, if train_len) walk-forward with purging.

    At each refit time T: training rows are r with r + H < T (label fully observed before T).
    The decision threshold is picked on the last `val_frac` of those rows after refitting on
    the earlier part (with an H-row gap), then the model is refit on all known rows.
    Predicts every row in [T, T+retrain). Returns oos probabilities (NaN where not predicted)
    and per-refit thresholds (balanced-accuracy optimal, and validation top-decile).
    """
    X = np.asarray(X, dtype=np.float32)
    n = len(y)
    proba = np.full(n, np.nan)
    thr = np.full(n, np.nan)
    thr_q90 = np.full(n, np.nan)
    for T in range(warmup, n, retrain):
        hi = T - H                                   # rows < hi have r + H < T
        lo = 0 if train_len is None else max(0, hi - train_len)
        idx = np.arange(lo, hi)
        idx = idx[~np.isnan(y[idx])]
        if len(idx) < min_train or len(np.unique(y[idx])) < 2:
            continue
        cut = int(len(idx) * (1 - val_frac))
        fit_i, val_i = idx[:max(cut - H, 0)], idx[cut:]
        t_best, t_q90 = 0.5, 0.9
        if len(fit_i) > min_train // 2 and len(np.unique(y[fit_i])) == 2 and len(np.unique(y[val_i])) == 2:
            m = clone(model).fit(X[fit_i], y[fit_i])
            pv = m.predict_proba(X[val_i])[:, 1]
            t_best = _pick_threshold(pv, y[val_i])
            t_q90 = float(np.quantile(pv, 0.9))      # stricter: top-decile confidence
        m = clone(model).fit(X[idx], y[idx])
        te = np.arange(T, min(T + retrain, n))
        proba[te] = m.predict_proba(X[te])[:, 1]
        thr[te] = t_best
        thr_q90[te] = t_q90
    return proba, thr, thr_q90


def _pick_threshold(p, y):
    """Threshold maximising balanced accuracy on validation (coarse grid)."""
    best, bt = -1, 0.5
    for t in np.linspace(0.2, 0.8, 25):
        yh = p >= t
        tpr = (yh & (y == 1)).sum() / max((y == 1).sum(), 1)
        tnr = (~yh & (y == 0)).sum() / max((y == 0).sum(), 1)
        ba = (tpr + tnr) / 2
        if ba > best:
            best, bt = ba, t
    return bt
