"""Does the feature count hurt training? Validation-only (test partition never scored).

Same setup as experiments/feature_importance.py (xyz:SP500, fall, bracket 5 bps / stop 1x, H 600 s, look-back 600 s,
decision 60 s, grid 30 s, all feature groups incl. deep_book = 257 features).

Curves, all scored on the validation partition:
  A. top-k features, ranked by LightGBM gain on a model fitted on TRAIN ONLY (early-stopped on the last 20 % of
     train), so the ranking never sees validation.  k = 3 .. 257.  LightGBM and logistic regression.
  B. random k-feature subsets (3 seeds) -> is it the count or which features?
  C. all 257 features + N pure-noise columns -> robustness to useless dimensions.
  D. training-size curve (most recent fraction of train) for k = 10 vs 257 -> is data or dimension the limit?
Metrics: AUC, AP, logloss on val, and dir_auc = AUC of the score for tp vs sl among rows whose bracket exited
(timeouts excluded), i.e. direction skill rather than volatility skill.

Usage: uv run python experiments/feature_dim_curve.py [--out results/feature_dim]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score  # noqa: E402

from hftlab import config as C  # noqa: E402
from hftlab import dataset as D  # noqa: E402
from hftlab.models import make_adapter, validate_params  # noqa: E402
from hftlab.splits import assign, boundaries  # noqa: E402

KS = [3, 5, 10, 20, 40, 80, 160, 257]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/feature_dim")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)

    dcfg = C.DatasetConfig(start="2026-04-09T00:00:00", end="2026-11-02T00:00:00", sample_step_s=30,
                           feature_groups=list(C.FEATURE_GROUPS), lookback_s=600, horizons_s=[600])
    man = D.prepare(dcfg, log=lambda m: None)
    data = D.load_dataset(man, 5, 600, 600, side="fall", kind="bracket", stop_mult=1.0, decision_step_s=60)
    X, y, t, outc = data["X"], data["y"].astype(int), data["t"], np.asarray(data["out_fall"])
    parts = boundaries(man["period"]["start_ms"], man["period"]["end_ms"], C.SplitConfig())
    part, _ = assign(t, parts, 600_000, 60_000)
    tr, va = np.flatnonzero(part == "train"), np.flatnonzero(part == "val")
    Xtr, ytr, Xva, yva = X.iloc[tr], y[tr], X.iloc[va], y[va]
    exited = np.isin(outc[va], [0, 1])
    cols = list(X.columns)
    log(f"train {len(tr):,} pos {ytr.sum():,}  val {len(va):,} pos {yva.sum():,}  features {len(cols)}  "
        f"val exited {exited.sum():,}")

    def score(yv, p):
        return {"auc": roc_auc_score(yv, p), "ap": average_precision_score(yv, p),
                "logloss": log_loss(yv, np.clip(p, 1e-7, 1 - 1e-7)),
                "dir_auc": roc_auc_score(yv[exited], p[exited])}

    def run(model, fcols, Xt=None, yt=None, Xv=None, Xe=None, ye=None):
        Xt = Xtr[fcols] if Xt is None else Xt
        yt = ytr if yt is None else yt
        Xv = Xva[fcols] if Xv is None else Xv
        m = make_adapter(model, validate_params(model, {}), 42, "cpu")
        m.feature_names = list(Xt.columns)
        if model == "lightgbm":   # early stop on val, as the lab does
            m.fit(Xt.values, yt, Xv.values, yva, log=lambda *_: None)
        else:
            m.fit(Xt.values, yt, None, None, log=lambda *_: None)
        tr_p = m.predict_score(Xt.values)
        r = score(yva, m.predict_score(Xv.values))
        r["train_auc"] = roc_auc_score(yt, tr_p)
        r["best_iter"] = getattr(m, "best_iter", None)
        return r

    # ranking on train only: fit on first 80 % of train, early stop on last 20 %
    cut = int(len(tr) * 0.8)
    rk = make_adapter("lightgbm", validate_params("lightgbm", {}), 42, "cpu")
    rk.feature_names = cols
    rk.fit(Xtr.values[:cut], ytr[:cut], Xtr.values[cut:], ytr[cut:], log=lambda *_: None)
    gain = pd.Series(rk.feature_importance()).reindex(cols).fillna(0).sort_values(ascending=False)
    ranked = list(gain.index)
    log(f"train-only ranking: top 10 = {ranked[:10]}; zero-gain features = {(gain == 0).sum()}")

    rows = []
    # A. top-k
    for k in KS:
        for model in ("lightgbm", "logreg"):
            r = run(model, ranked[:k])
            rows.append({"curve": "A_topk", "model": model, "k": k, **r})
            log(f"A top-{k:3d} {model:8s} auc {r['auc']:.4f} ap {r['ap']:.4f} ll {r['logloss']:.4f} "
                f"dir {r['dir_auc']:.4f} train_auc {r['train_auc']:.4f} it {r['best_iter']}")
    # B. random subsets
    rng = np.random.default_rng(0)
    for k in [5, 10, 20, 40, 80, 160]:
        for s in range(3):
            fc = list(rng.choice(cols, k, replace=False))
            r = run("lightgbm", fc)
            rows.append({"curve": "B_random", "model": "lightgbm", "k": k, "seed": s, **r})
            log(f"B rand-{k:3d} s{s} auc {r['auc']:.4f} ap {r['ap']:.4f} dir {r['dir_auc']:.4f}")
    # C. noise columns
    for n_noise in [0, 250, 1000]:
        nt = pd.DataFrame(rng.standard_normal((len(tr), n_noise)).astype(np.float32), index=Xtr.index,
                          columns=[f"noise{i}" for i in range(n_noise)])
        nv = pd.DataFrame(rng.standard_normal((len(va), n_noise)).astype(np.float32), index=Xva.index, columns=nt.columns)
        for model in ("lightgbm", "logreg"):
            r = run(model, cols, Xt=pd.concat([Xtr, nt], axis=1), Xv=pd.concat([Xva, nv], axis=1))
            rows.append({"curve": "C_noise", "model": model, "k": len(cols) + n_noise, "n_noise": n_noise, **r})
            log(f"C +{n_noise:4d} noise {model:8s} auc {r['auc']:.4f} ap {r['ap']:.4f} dir {r['dir_auc']:.4f} "
                f"train_auc {r['train_auc']:.4f}")
    # D. training size (most recent fraction of train, so the train->val gap is unchanged)
    for frac in [0.05, 0.1, 0.25, 0.5, 1.0]:
        n = max(int(len(tr) * frac), 1000)
        for k in (10, 257):
            fc = ranked[:k]
            r = run("lightgbm", fc, Xt=Xtr[fc].iloc[-n:], yt=ytr[-n:])
            rows.append({"curve": "D_size", "model": "lightgbm", "k": k, "train_frac": frac, "train_rows": n,
                         "train_pos": int(ytr[-n:].sum()), **r})
            log(f"D frac {frac:4.2f} ({n:7,} rows, {int(ytr[-n:].sum()):6,} pos) k={k:3d} auc {r['auc']:.4f} "
                f"ap {r['ap']:.4f} dir {r['dir_auc']:.4f} train_auc {r['train_auc']:.4f}")

    df = pd.DataFrame(rows)
    df.to_csv(out / "curves.csv", index=False)
    gain.to_csv(out / "train_only_gain_ranking.csv", header=["gain"])
    (out / "summary.json").write_text(json.dumps({"train": int(len(tr)), "train_pos": int(ytr.sum()), "val": int(len(va)),
                                                  "val_pos": int(yva.sum()), "features": len(cols),
                                                  "seconds": round(time.time() - t0)}, indent=1))
    log(f"done -> {out}")


if __name__ == "__main__":
    main()
