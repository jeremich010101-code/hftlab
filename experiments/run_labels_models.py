"""Label x model comparison on DEV days only (hold-out untouched).

Walk-forward by day over the first 60% of days: train on dev[:i], test dev[i:i+10], i = 20, 30, ...
Every label is the outcome of a concrete bracket trade, so each label also has a trade value:
  touch  : take profit at theta within H, no stop                     (current label)
  tb1    : take profit theta before stop theta (time exit at H)
  tb05   : take profit theta before stop theta/2
  ret    : return at t+H >= theta  (pure time exit)
  vol    : tb1 with theta = k * realised vol scaled to H (k in {1, 2} stands in for theta)
Metrics (pooled over test days): base rate, AUC, PR-AUC, precision at 10/20 % recall, and for the
top-5 % / top-1 % signals (threshold = quantile of predictions on the TRAINING days) precision,
recall and mean net bps per signal of the label's own bracket (overlapping, signal quality only).
"""
import argparse
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hft.outcomes import bracket

STEP = 10
LABELS = ('touch', 'tb1', 'tb05', 'ret', 'vol')
QS = (0.95, 0.99)


def bracket_spec(label, theta, H, f_rows):
    """(tp, sl, label-from-outcome) for one label. theta is k for 'vol'."""
    if label == 'touch':
        return theta, None
    if label == 'tb1':
        return theta, theta
    if label == 'tb05':
        return theta, theta / 2
    if label == 'vol':
        # rv_900 is in bps over 900 s; scale to H, floor at 10 bps (> round-trip fee)
        s = np.maximum(f_rows['rv_900'].to_numpy() * np.sqrt(H / 900) * theta, 10.0) / 1e4
        return s, s
    raise ValueError(label)


def day_targets(g, f, side, H, theta):
    rows = np.arange(0, len(g) - H - 1, STEP)
    fr = f.iloc[rows]
    out = {}
    for lab in LABELS:
        if lab == 'ret':
            o = bracket(g, rows, side, H, tp=10.0)          # unreachable tp -> pure time exit
            out[lab] = ((o['r_time'] >= theta * 1e4).astype(np.int8), o['net'])
        else:
            if (lab == 'vol') != (theta >= 1):               # vol uses k >= 1, others theta < 1
                continue
            tp, sl = bracket_spec(lab, theta, H, fr)
            o = bracket(g, rows, side, H, tp, sl)
            out[lab] = (o['hit_tp'].astype(np.int8), o['net'])
    if theta >= 1:
        out.pop('ret', None)
    return rows, fr.to_numpy(np.float32), out


# ---------------------------------------------------------------- models
def m_logreg():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import QuantileTransformer
    return make_pipeline(QuantileTransformer(n_quantiles=200, output_distribution='normal', subsample=200000),
                         LogisticRegression(C=0.1, class_weight='balanced', max_iter=500))


def m_lgb():
    import lightgbm as lgb
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=500,
                              subsample=0.5, subsample_freq=1, colsample_bytree=0.7, reg_lambda=10.0,
                              class_weight='balanced', verbose=-1, n_jobs=16)


class LgbES:
    """Larger LightGBM, unweighted, early-stopped on the last 20 % of training days."""
    def fit(self, X, y, groups):
        import lightgbm as lgb
        cut = np.quantile(groups, 0.8)
        tr, va = groups < cut, groups >= cut
        self.m = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.02, num_leaves=63, min_child_samples=300,
                                    subsample=0.7, subsample_freq=1, colsample_bytree=0.6, reg_lambda=5.0,
                                    verbose=-1, n_jobs=16)
        self.m.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], eval_metric='average_precision',
                   callbacks=[lgb.early_stopping(100, verbose=False)])
        n = max(self.m.best_iteration_ or 100, 50)
        self.m = lgb.LGBMClassifier(**{**self.m.get_params(), 'n_estimators': n}).fit(X, y)
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(X)


class MLP:
    """3-layer MLP on quantile-normalised features (GPU), early-stopped on the last 20 % of days."""
    def fit(self, X, y, groups):
        import torch
        from sklearn.preprocessing import QuantileTransformer
        self.qt = QuantileTransformer(n_quantiles=200, output_distribution='normal', subsample=200000).fit(X)
        Xt = self.qt.transform(X).astype(np.float32)
        cut = np.quantile(groups, 0.8)
        tr, va = groups < cut, groups >= cut
        dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        torch.manual_seed(0)
        d = X.shape[1]
        net = torch.nn.Sequential(torch.nn.Linear(d, 128), torch.nn.GELU(), torch.nn.Dropout(0.2),
                                  torch.nn.Linear(128, 64), torch.nn.GELU(), torch.nn.Dropout(0.2),
                                  torch.nn.Linear(64, 1)).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
        pw = torch.tensor((1 - y[tr].mean()) / max(y[tr].mean(), 1e-3), device=dev)
        lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
        Xtr, ytr = torch.tensor(Xt[tr], device=dev), torch.tensor(y[tr], dtype=torch.float32, device=dev)
        Xva = torch.tensor(Xt[va], device=dev)
        best, best_state, bad = -1, None, 0
        for ep in range(40):
            net.train()
            perm = torch.randperm(len(Xtr), device=dev)
            for k in range(0, len(perm), 2048):
                b = perm[k:k + 2048]
                opt.zero_grad(); lossf(net(Xtr[b]).squeeze(1), ytr[b]).backward(); opt.step()
            net.eval()
            with torch.no_grad():
                pv = net(Xva).squeeze(1).cpu().numpy()
            ap = average_precision_score(y[va], pv)
            if ap > best:
                best, bad = ap, 0
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= 5:
                    break
        net.load_state_dict(best_state); net.eval()
        self.net, self.dev = net, dev
        return self

    def predict_proba(self, X):
        import torch
        with torch.no_grad():
            z = self.net(torch.tensor(self.qt.transform(X).astype(np.float32), device=self.dev)).squeeze(1)
            p = torch.sigmoid(z).cpu().numpy()
        return np.c_[1 - p, p]


MODELS = {'logreg': m_logreg, 'lgb': m_lgb, 'lgb_es': LgbES, 'mlp': MLP}


def fit(name, X, y, groups):
    m = MODELS[name]()
    return m.fit(X, y, groups) if name in ('lgb_es', 'mlp') else m.fit(X, y)


def prec_at_recall(y, p, r):
    pr, rc, _ = precision_recall_curve(y, p)
    ok = rc >= r
    return float(pr[ok].max()) if ok.any() else np.nan


def evaluate(y, p, net, sig):
    rec = {'n': len(y), 'base': y.mean(), 'auc': roc_auc_score(y, p), 'ap': average_precision_score(y, p),
           'p@r10': prec_at_recall(y, p, 0.1), 'p@r20': prec_at_recall(y, p, 0.2),
           'net_all': net.mean()}
    for q, s in sig.items():
        k = f'{int(round(q * 100))}'
        rec[f'fire{k}'] = s.mean()
        rec[f'prec{k}'] = y[s].mean() if s.any() else np.nan
        rec[f'rec{k}'] = (y * s).sum() / y.sum()
        rec[f'net{k}'] = net[s].mean() if s.any() else np.nan
        rec[f'n{k}'] = int(s.sum())
    return rec


def run_target(days, dev, side, H, theta, models, cache):
    tag = f'{"short" if side < 0 else "long"}_th{theta}_H{H}'
    path = os.path.join(cache, f'tgt_{tag}.pkl')
    if os.path.exists(path):
        D = pickle.load(open(path, 'rb'))
    else:
        D = {d: day_targets(*days[d], side, H, theta) for d in dev}
        pickle.dump(D, open(path, 'wb'))
    labs = list(next(iter(D.values()))[2])
    out = []
    for lab in labs:
        for mn in models:
            P = {}
            for i in range(20, len(dev), 10):
                tr = dev[:i]
                X = np.vstack([D[d][1] for d in tr])
                y = np.concatenate([D[d][2][lab][0] for d in tr])
                grp = np.concatenate([np.full(len(D[d][0]), j) for j, d in enumerate(tr)])
                if y.sum() < 50:
                    continue
                m = fit(mn, X, y, grp)
                pt = m.predict_proba(X)[:, 1]
                thr = {q: np.quantile(pt, q) for q in QS}
                for d in dev[i:i + 10]:
                    P[d] = (m.predict_proba(D[d][1])[:, 1], thr)
            y = np.concatenate([D[d][2][lab][0] for d in P])
            net = np.concatenate([D[d][2][lab][1] for d in P])
            p = np.concatenate([P[d][0] for d in P])
            sig = {q: np.concatenate([P[d][0] >= P[d][1][q] for d in P]) for q in QS}
            out.append({'label': lab, 'model': mn, 'side': 'short' if side < 0 else 'long', 'theta': theta,
                        'H': H, 'days': len(P), **evaluate(y.astype(float), p, net, sig)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--symbols', default='SPYUSDT,QQQUSDT')
    ap.add_argument('--thetas', default='0.001,0.002,1,2')     # >= 1 -> vol-label multiplier k
    ap.add_argument('--horizons', default='300,900,1800')
    ap.add_argument('--models', default='logreg,lgb,lgb_es')
    ap.add_argument('--out', default='results/labels_models')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    models = a.models.split(',')
    res_path = os.path.join(a.out, f'summary_{"_".join(models)}.csv')
    allres = []
    for s in a.symbols.split(','):
        days = pickle.load(open(f'results/binance/{s}_days.pkl', 'rb'))
        names = sorted(days)
        dev = names[:int(len(names) * 0.6)]                       # hold-out days never loaded below
        cache = os.path.join(a.out, s); os.makedirs(cache, exist_ok=True)
        for th in map(float, a.thetas.split(',')):
            th = int(th) if th >= 1 else th
            for H in map(int, a.horizons.split(',')):
                for side in (-1, 1):
                    t0 = time.time()
                    r = run_target(days, dev, side, H, th, models, cache)
                    for x in r:
                        x['sym'] = s[:3]
                        print(f"{s[:3]} {x['side']:5s} th={th} H={H:4d} {x['label']:5s} {x['model']:6s} "
                              f"base={x['base']:.3f} auc={x['auc']:.3f} ap={x['ap']:.3f} p@r20={x['p@r20']:.3f} "
                              f"prec95={x['prec95']:.3f} net95={x['net95']:6.2f} net99={x['net99']:6.2f} "
                              f"all={x['net_all']:6.2f}", flush=True)
                    allres += r
                    print(f'  [{time.time() - t0:.0f}s]', flush=True)
                    pd.DataFrame(allres).to_csv(res_path, index=False)


if __name__ == '__main__':
    main()
