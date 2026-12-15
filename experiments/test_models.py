"""Model zoo on the QQQUSDT US-hours 60 min dataset (labels from test_qqq_brackets.py).

Targets: short/long x (TP16 no stop, TP25 no stop, TP25 stop 1x).
Same walk-forward for every model: fold k tests days[40+10k : 50+10k]; the model is fit on the
training days minus their last 10, which are the validation days (early stopping and the
top-q signal threshold). No refit. DEV = test days 40..79, HOLD = 80..143 (both already seen).

Tabular models get the 34 snapshot features. Sequence models get the last 60 one-minute bars
(9 channels, data up to the decision second only) + the 34 features, one multi-task net for all
6 targets. 'mlp' = same net head on the 34 features only (reference for the sequence encoders).
SVC: RBF on a random 10k rows of the fit days (full kernel SVC is O(n^2)); score = decision_function.

PnL: one position per side, freed at its own exit; net = gross - 8 bps fee - 2 x slip.
be_own = break-even hit rate from the wins/misses of the trades actually taken.
Usage: python experiments/test_models.py D:/Ron-Workspace/Research/Trading/downloads [models...]
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.run_labels_models import m_lgb, m_logreg
from experiments.test_qqq_brackets import DATA, one_pos
from experiments.test_qqq_h60 import NON_FEAT
from hft.binance import US_CLOSE, US_OPEN, build_day

OUT = 'results/models'
OUTCOMES = 'results/qqq_brackets/outcomes.parquet'
SYMBOL, PAD, STEP, SEQ = 'QQQUSDT', 3600, 60, 60
TARGETS = [f'{s}_tp{tp}_sl{sl}' for s in ('short', 'long') for tp, sl in ((16, 'none'), (25, 'none'), (25, '1x'))]
FEE_RT, SLIPS, QS = 8.0, (0.0, 1.0, 2.0), (0.05, 0.10, 0.20)
FIRST, BLOCK, DEV_END = 40, 10, 80
TAB = ('logreg', 'lgb', 'rf', 'et', 'ada', 'xgb', 'svc')
NETS = ('mlp', 'lstm', 'gru', 'resnet', 'attn')


# ------------------------------------------------------------------ sequences
def minute_bars(g):
    """Per-minute bars over the whole padded grid (len(g) is a multiple of 60)."""
    n = len(g) // 60
    r = lambda c: g[c].to_numpy()[:n * 60].reshape(n, 60)
    mid, vol, sv, nt = r('mid'), r('volume'), r('signed_vol'), r('n_ticks')
    close = mid[:, -1]
    prev = np.r_[mid[0, 0], close[:-1]]
    r1 = np.diff(np.c_[prev, mid], axis=1) / mid * 1e4
    v = vol.sum(1)
    b = np.c_[(close / prev - 1) * 1e4,                       # bar return, bps
              (mid.max(1) - mid.min(1)) / close * 1e4,          # range, bps
              np.sqrt((r1 ** 2).sum(1)),                        # realised vol, bps
              np.log1p(v),
              np.where(v > 0, sv.sum(1) / np.maximum(v, 1e-12), 0),   # flow imbalance
              np.log1p(nt.sum(1))]
    dep = [np.nan_to_num(r(f'dimb_{L}')[:, -1]) for L in (0.2, 1.0, 2.0)]
    return np.c_[b, np.stack(dep, 1)].astype(np.float32)


def build_sequences(root, df):
    path = f'{OUT}/sequences.npy'
    if os.path.exists(path):
        return np.load(path)
    t = np.arange(PAD + STEP - 1, PAD + (US_CLOSE - US_OPEN), STEP)
    m_last = (t + 1) // 60 - 1                       # last complete minute bar at the decision
    out = []
    for day in sorted(df.day.unique()):
        bars = minute_bars(build_day(root, SYMBOL, day, start=US_OPEN - PAD, end=US_CLOSE + PAD))
        idx = m_last[:, None] - np.arange(SEQ - 1, -1, -1)[None, :]
        assert idx.min() >= 0
        out.append(bars[idx])
        print('seq', day, flush=True)
    S = np.concatenate(out)
    np.save(path, S)
    return S


# ------------------------------------------------------------------ tabular models
def tab_model(name):
    from sklearn.ensemble import AdaBoostClassifier, ExtraTreesClassifier, RandomForestClassifier
    from sklearn.tree import DecisionTreeClassifier
    if name == 'logreg':
        return m_logreg()
    if name == 'lgb':
        return m_lgb()
    if name == 'rf':
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=200, max_features='sqrt',
                                      class_weight='balanced_subsample', n_jobs=-1, random_state=0)
    if name == 'et':
        return ExtraTreesClassifier(n_estimators=300, min_samples_leaf=200, max_features='sqrt',
                                    class_weight='balanced_subsample', n_jobs=-1, random_state=0)
    if name == 'ada':
        return AdaBoostClassifier(DecisionTreeClassifier(max_depth=3, min_samples_leaf=200),
                                  n_estimators=200, learning_rate=0.1, random_state=0)
    raise ValueError(name)


def fit_predict_tab(name, Xf, yf, Xv, yv, Xt):
    """Returns (validation scores, test scores)."""
    if name == 'xgb':
        import xgboost as xgb
        m = xgb.XGBClassifier(n_estimators=1000, max_depth=4, learning_rate=0.03, subsample=0.7,
                              colsample_bytree=0.7, min_child_weight=50, reg_lambda=10.0,
                              tree_method='hist', device='cuda', eval_metric='logloss',
                              early_stopping_rounds=50, verbosity=0)
        m.fit(Xf, yf, eval_set=[(Xv, yv)], verbose=False)
        return m.predict_proba(Xv)[:, 1], m.predict_proba(Xt)[:, 1]
    if name == 'svc':
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import QuantileTransformer
        from sklearn.svm import SVC
        i = np.random.default_rng(0).choice(len(Xf), min(10000, len(Xf)), replace=False)
        m = make_pipeline(QuantileTransformer(n_quantiles=200, output_distribution='normal'),
                          SVC(kernel='rbf', C=1.0, gamma='scale', class_weight='balanced'))
        m.fit(Xf[i], yf[i])
        return m.decision_function(Xv), m.decision_function(Xt)
    m = tab_model(name).fit(Xf, yf)
    return m.predict_proba(Xv)[:, 1], m.predict_proba(Xt)[:, 1]


# ------------------------------------------------------------------ neural nets (multi-task)
def make_net(kind, n_seq, n_stat, n_out):
    import torch
    from torch import nn
    H = 64

    class Res1d(nn.Module):
        def __init__(self, c, d):
            super().__init__()
            self.b = nn.Sequential(nn.Conv1d(c, c, 3, padding=d, dilation=d), nn.BatchNorm1d(c), nn.GELU(),
                                   nn.Conv1d(c, c, 3, padding=d, dilation=d), nn.BatchNorm1d(c))
            self.a = nn.GELU()

        def forward(self, x):
            return self.a(x + self.b(x))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.kind = kind
            if kind in ('lstm', 'gru'):
                self.enc = (nn.LSTM if kind == 'lstm' else nn.GRU)(n_seq, H, num_layers=2, batch_first=True,
                                                                   dropout=0.2)
            elif kind == 'resnet':
                self.inp = nn.Conv1d(n_seq, H, 1)
                self.enc = nn.Sequential(*[Res1d(H, d) for d in (1, 2, 4, 8)])
            elif kind == 'attn':
                self.inp = nn.Linear(n_seq, H)
                self.pos = nn.Parameter(torch.zeros(1, SEQ, H))
                self.cls = nn.Parameter(torch.zeros(1, 1, H))
                layer = nn.TransformerEncoderLayer(H, 4, 128, dropout=0.2, batch_first=True, norm_first=True)
                self.enc = nn.TransformerEncoder(layer, 2)
            d_in = n_stat + (0 if kind == 'mlp' else H)
            self.head = nn.Sequential(nn.Linear(d_in, 128), nn.GELU(), nn.Dropout(0.2),
                                      nn.Linear(128, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, n_out))

        def forward(self, s, x):
            if self.kind == 'mlp':
                z = x
            else:
                if self.kind in ('lstm', 'gru'):
                    h = self.enc(s)[0][:, -1]
                elif self.kind == 'resnet':
                    h = self.enc(self.inp(s.transpose(1, 2))).mean(2)
                else:
                    e = torch.cat([self.cls.expand(len(s), -1, -1), self.inp(s) + self.pos], 1)
                    h = self.enc(e)[:, 0]
                z = torch.cat([h, x], 1)
            return self.head(z)

    return Net()


def fit_predict_net(kind, Sf, Xf, Yf, Sv, Xv, Yv, St, Xt, seed=0):
    import torch
    from sklearn.preprocessing import QuantileTransformer
    dev = 'cuda'
    torch.manual_seed(seed)
    qt = QuantileTransformer(n_quantiles=200, output_distribution='normal').fit(Xf)
    mu, sd = Sf.reshape(-1, Sf.shape[2]).mean(0), Sf.reshape(-1, Sf.shape[2]).std(0) + 1e-6
    prep = lambda S, X: (torch.tensor(np.clip((S - mu) / sd, -10, 10), dtype=torch.float32, device=dev),
                         torch.tensor(qt.transform(X), dtype=torch.float32, device=dev))
    sf, xf = prep(Sf, Xf)
    sv, xv = prep(Sv, Xv)
    st, xt = prep(St, Xt)
    yf = torch.tensor(Yf, dtype=torch.float32, device=dev)
    yv = torch.tensor(Yv, dtype=torch.float32, device=dev)
    net = make_net(kind, Sf.shape[2], Xf.shape[1], Yf.shape[1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    lossf = torch.nn.BCEWithLogitsLoss()

    def predict(s, x):
        net.eval()
        with torch.no_grad():
            return torch.cat([torch.sigmoid(net(s[i:i + 4096], x[i:i + 4096])) for i in range(0, len(s), 4096)])

    best, state, bad = np.inf, None, 0
    for ep in range(30):
        net.train()
        perm = torch.randperm(len(sf), device=dev)
        for k in range(0, len(perm), 512):
            b = perm[k:k + 512]
            opt.zero_grad()
            lossf(net(sf[b], xf[b]), yf[b]).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        pv = predict(sv, xv).clamp(1e-6, 1 - 1e-6)
        vl = float(torch.nn.functional.binary_cross_entropy(pv, yv))
        if vl < best - 1e-4:
            best, bad = vl, 0
            state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 4:
                break
    net.load_state_dict(state)
    return predict(sv, xv).cpu().numpy(), predict(st, xt).cpu().numpy()


# ------------------------------------------------------------------ main
def main():
    root = sys.argv[1]
    models = sys.argv[2:] or list(TAB + NETS)
    os.makedirs(OUT, exist_ok=True)
    df = pd.read_parquet(DATA)
    oc = pd.read_parquet(OUTCOMES)
    assert (oc.day.to_numpy() == df.day.to_numpy()).all()
    feats = [c for c in df.columns if c not in NON_FEAT]
    X = df[feats].to_numpy(np.float32)
    Y = oc[[f'y_{t}' for t in TARGETS]].to_numpy(np.float32)
    S = build_sequences(root, df) if any(m in NETS for m in models) else None
    days = np.array(sorted(df.day.unique()))
    day, minute = df.day.to_numpy(), df.minute_of_session.to_numpy()
    folds = [(days[:i], days[i:i + BLOCK]) for i in range(FIRST, len(days), BLOCK)]

    for m in models:
        path = f'{OUT}/pred_{m}.parquet'
        if os.path.exists(path):
            continue
        t0 = time.time()
        P = {f'{t}': np.full(len(df), np.nan) for t in TARGETS}
        P.update({f'{t}_thr{q}': np.full(len(df), np.nan) for t in TARGETS for q in QS})
        for k, (trd, ted) in enumerate(folds):
            fi, va, te = np.isin(day, trd[:-BLOCK]), np.isin(day, trd[-BLOCK:]), np.isin(day, ted)
            if m in NETS:
                pv, pt = fit_predict_net(m, S[fi], X[fi], Y[fi], S[va], X[va], Y[va], S[te], X[te])
            else:
                res = [fit_predict_tab(m, X[fi], Y[fi, j], X[va], Y[va, j], X[te]) for j in range(len(TARGETS))]
                pv, pt = np.stack([r[0] for r in res], 1), np.stack([r[1] for r in res], 1)
            for j, t in enumerate(TARGETS):
                P[t][te] = pt[:, j]
                for q in QS:
                    P[f'{t}_thr{q}'][te] = np.quantile(pv[:, j], 1 - q)
        pd.DataFrame(P).to_parquet(path, index=False)
        print(f'{m}: {time.time() - t0:.0f} s', flush=True)

    # ------------------------------------------------------------------ evaluation
    period = np.where(np.isin(day, days[FIRST:DEV_END]), 'dev', np.where(np.isin(day, days[DEV_END:]), 'hold', ''))
    rows = []
    for m in models:
        P = pd.read_parquet(f'{OUT}/pred_{m}.parquet')
        for per in ('dev', 'hold'):
            msk = period == per
            nd = len(np.unique(day[msk]))
            for t in TARGETS:
                y, g = oc[f'y_{t}'].to_numpy()[msk], oc[f'g_{t}'].to_numpy()[msk]
                x, p = oc[f'x_{t}'].to_numpy()[msk], P[t].to_numpy()[msk]
                auc, ap = roc_auc_score(y, p), average_precision_score(y, p)
                for q in QS:
                    sig = p >= P[f'{t}_thr{q}'].to_numpy()[msk]
                    take = one_pos(day[msk], minute[msk], x, sig)
                    yt, gt = y[take], g[take]
                    for s in SLIPS:
                        c = FEE_RT + 2 * s
                        miss = gt[yt == 0].mean() if (yt == 0).any() else 0.0
                        win = gt[yt == 1].mean() if (yt == 1).any() else 0.0
                        dpn = pd.Series(gt - c, index=day[msk][take]).groupby(level=0).sum() \
                            .reindex(np.unique(day[msk]), fill_value=0)
                        rows.append(dict(period=per, model=m, target=t, top=q, slip=s, base_rate=y.mean(),
                                         auc=auc, prauc=ap, signal_rate=sig.mean(),
                                         precision=y[sig].mean() if sig.any() else np.nan,
                                         recall=(y.astype(bool) & sig).sum() / max(y.sum(), 1),
                                         trades=len(take), trades_day=len(take) / nd,
                                         hit_trade=yt.mean() if len(take) else np.nan,
                                         avg_win=win, avg_miss=miss,
                                         be_own=(c - miss) / (win - miss) if win > miss else np.nan,
                                         net_trade=(gt - c).mean() if len(take) else np.nan,
                                         total_bps=dpn.sum(),
                                         day_t=dpn.mean() / dpn.std() * np.sqrt(nd) if dpn.std() > 0 else np.nan,
                                         pos_days=(dpn > 0).mean()))
    ev = pd.DataFrame(rows)
    ev.to_csv(f'{OUT}/eval.csv', index=False)
    print(f'written {OUT}/eval.csv ({len(ev)} rows)')


if __name__ == '__main__':
    main()
