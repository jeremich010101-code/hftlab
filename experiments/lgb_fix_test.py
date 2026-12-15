"""Offline test of fixes for exp_20261109_131644_0bfeeb (SOL, bracket 20 bps / 1200 s / stop 1.5, LightGBM).

Same dataset and chronological split as the experiment (train / dev=val / holdout=test). Variants:
  A  original run (scores read from predictions.parquet)
  B  class_weight none (same hyperparameters)
  C  B + strong regularisation (lr .02, 15 leaves, colsample .4, min_child 2000)
  D  C trained on a 60 s decision grid (training rows only; evaluation on every row)
  V  C on a volatility-scaled bracket label: target = k * sigma_H (rv_bps_w600 scaled to 1200 s), median target = 20 bps
  R  direction model: train only on one-sided rows (exactly one of fall/rise hits), y = fall-first

Thresholds are set on dev score quantiles and applied unchanged to holdout. "net" = label gross bps
(touch-to-touch, signal-time reference, no latency / depth) minus 9 bps fees; "seq" = non-overlapping trades
(one position at a time) per side, as in the backtest's max_positions=1.
Usage: uv run python -m experiments.lgb_fix_test
"""
from __future__ import annotations

import json
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import roc_auc_score

from hftlab import config as C
from hftlab import dataset as D
from hftlab import market as M
from hftlab.labels import OUT_TP, BracketBook, bracket_outcome
from hftlab.splits import assign, boundaries

EID = "exp_20261109_131644_0bfeeb"
FEE = 9.0
QS = (0.05, 0.01, 0.005, 0.002)
OUT = C.ROOT / "results" / "lgb_fix_test"
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def relabel(man, t, bid, ask, target_bps, H_s, stop_mult):
    """bracket_labels with a per-row target, also returning exit time."""
    cfg = C.DatasetConfig(**man["config"])
    avail = set(M.raw_days(inst=cfg.instrument))
    n = len(t)
    tb = np.broadcast_to(np.asarray(target_bps, float), (n,))
    res = {f"{k}_{s}": np.full(n, np.nan) for k in ("y", "gross", "exit_t") for s in ("fall", "rise")}
    day = 86_400_000
    dk = t // day
    for d in np.unique(dk):
        rows = np.flatnonzero(dk == d)
        ds = [pd.Timestamp(int(x) * day, unit="ms", tz="UTC").strftime("%Y-%m-%d") for x in (d, d + 1)]
        b = pl.concat([D._top_of_book(cfg, x) for x in ds if x in avail]).unique("t", keep="last", maintain_order=True).sort("t")
        bk = BracketBook(b["t"].to_numpy(), b["bid"].to_numpy(), b["ask"].to_numpy())
        for side, ref, key in ((-1, bid, "fall"), (1, ask, "rise")):
            o = bracket_outcome(bk, t[rows], ref[rows], H_s * 1000, tb[rows], stop_mult, side)
            res[f"y_{key}"][rows] = (o["outcome"] == OUT_TP)
            res[f"gross_{key}"][rows] = o["gross_bps"]
            res[f"exit_t_{key}"][rows] = bk.t[np.clip(o["i_exit"], 0, len(bk.t) - 1)]
    return res


def fit(X, y, Xv, yv, prm, w=None, name=""):
    p = {"objective": "binary", "metric": ["binary_logloss"], "bagging_freq": 1, "seed": 42, "deterministic": True,
         "num_threads": 0, "verbose": -1} | prm
    hist = {}
    m = lgb.train(p, lgb.Dataset(X, y, weight=w), 2000, valid_sets=[lgb.Dataset(Xv, yv)], valid_names=["val"],
                  callbacks=[lgb.early_stopping(100 if p["learning_rate"] < .05 else 50, verbose=False), lgb.record_evaluation(hist)])
    log(f"  fit {name}: best_iter={m.best_iteration} of {len(hist['val']['binary_logloss'])}")
    return m


def seq_trades(t, sig, exit_t, gross):
    """Non-overlapping trades in time order; returns gross bps of taken trades."""
    ii = np.flatnonzero(sig)
    busy, taken = -1, []
    for i in ii:
        if t[i] >= busy:
            taken.append(i)
            busy = exit_t[i] + 1000          # +1 s latency slack
    return gross[np.array(taken, int)]


def evaluate(tag, side, s_dev, s_ho, y_dev, y_ho, g_dev, g_ho, t_dev, t_ho, x_dev, x_ho):
    rows = []
    for q in QS:
        thr = np.quantile(s_dev, 1 - q)
        r = {"variant": tag, "side": side, "top_q": q}
        for seg, s, y, g, tt, xt in (("dev", s_dev, y_dev, g_dev, t_dev, x_dev), ("ho", s_ho, y_ho, g_ho, t_ho, x_ho)):
            m = s >= thr
            sq = seq_trades(tt, m, xt, g)
            r |= {f"{seg}_n": int(m.sum()), f"{seg}_prec": y[m].mean() if m.any() else np.nan,
                  f"{seg}_net": g[m].mean() - FEE if m.any() else np.nan,
                  f"{seg}_seq_n": len(sq), f"{seg}_seq_net": sq.mean() - FEE if len(sq) else np.nan}
        rows.append(r)
    r0 = {"variant": tag, "side": side, "top_q": "all", "dev_auc": roc_auc_score(y_dev, s_dev), "ho_auc": roc_auc_score(y_ho, s_ho),
          "dev_prev": y_dev.mean(), "ho_prev": y_ho.mean()}
    log(f"  {tag}/{side}: AUC dev {r0['dev_auc']:.4f} ho {r0['ho_auc']:.4f} | " +
        " ".join(f"top{q['top_q']*100:g}% prec {q['dev_prec']:.3f}/{q['ho_prec']:.3f} seq_net {q['dev_seq_net']:+.2f}/{q['ho_seq_net']:+.2f} (n={q['ho_seq_n']})"
                 for q in rows))
    return [r0] + rows


def main():
    rdir = C.RUNS_DIR / EID
    cfg = C.ExperimentConfig(**json.loads((rdir / "config.json").read_text()))
    man = D.prepare(cfg.dataset, log=lambda *_: None)
    data = D.load_dataset(man, 20, 1200, 1200, side="both", kind="bracket", stop_mult=1.5)
    X = data["X"].to_numpy(np.float32)
    cols = data["feature_names"]
    del data["X"]
    t, bid, ask = data["t"], data["bid"], data["ask"]
    log(f"loaded {X.shape}")
    parts = boundaries(man["period"]["start_ms"], man["period"]["end_ms"], cfg.split)
    part, _ = assign(t, parts, 1200_000, 60_000)
    tr, dv, ho = (np.flatnonzero(part == n) for n in ("train", "val", "test"))
    log(f"split train {len(tr):,} dev {len(dv):,} holdout {len(ho):,}")

    base = relabel(man, t, bid, ask, 20.0, 1200, 1.5)
    for s in ("fall", "rise"):
        agree = (base[f"y_{s}"] == data[f"y_{s}"]).mean()
        log(f"relabel check {s}: agreement with hftlab label {agree:.6f}")
    # volatility-scaled target
    rv = X[:, cols.index("rv_bps_w600")].astype(float)
    rv = np.where(np.isfinite(rv) & (rv > 0), rv, np.nanmedian(rv[tr]))
    sig_h = rv * np.sqrt(1200 / 3600)
    k = 20.0 / np.median(sig_h[tr])
    tgt = np.clip(k * sig_h, 5, 80)
    log(f"vol-scaled target: k={k:.3f}, target quantiles (train) 10/50/90% = {np.quantile(tgt[tr], [.1, .5, .9]).round(1)}")
    vol = relabel(man, t, bid, ask, tgt, 1200, 1.5)
    for s in ("fall", "rise"):
        log(f"vol label {s}: prevalence train {vol[f'y_{s}'][tr].mean():.4f}; corr(y, rv) fixed={np.corrcoef(base[f'y_{s}'][tr], rv[tr])[0,1]:.3f} "
            f"scaled={np.corrcoef(vol[f'y_{s}'][tr], rv[tr])[0,1]:.3f}")

    def ev(tag, side, s_dv, s_ho, L):
        return evaluate(tag, side, s_dv, s_ho, L[f"y_{side}"][dv], L[f"y_{side}"][ho], L[f"gross_{side}"][dv], L[f"gross_{side}"][ho],
                        t[dv], t[ho], L[f"exit_t_{side}"][dv], L[f"exit_t_{side}"][ho])

    res = []
    # A: original scores
    pr = pd.read_parquet(rdir / "predictions.parquet")
    for side in ("fall", "rise"):
        a_dv = pr[pr.segment == "dev"].set_index("t")[f"score_{side}"].reindex(t[dv]).to_numpy()
        a_ho = pr[pr.segment == "holdout"].set_index("t")[f"score_{side}"].reindex(t[ho]).to_numpy()
        assert np.isfinite(a_dv).all() and np.isfinite(a_ho).all(), "prediction rows do not align"
        res += ev("A_orig", side, a_dv, a_ho, base)

    P0 = {"learning_rate": .05, "num_leaves": 31, "bagging_fraction": .8, "feature_fraction": .7, "lambda_l2": 1, "min_data_in_leaf": 200}
    PR = {"learning_rate": .02, "num_leaves": 15, "bagging_fraction": .7, "feature_fraction": .4, "lambda_l2": 10, "min_data_in_leaf": 2000}
    grid60 = tr[t[tr] % 60_000 == 0]
    scores = {}
    for side in ("fall", "rise"):
        y = base[f"y_{side}"]
        for tag, prm, idx, L in (("B_noweight", P0, tr, base), ("C_reg", PR, tr, base), ("D_reg_60s", PR, grid60, base),
                                 ("V_volscaled", PR, tr, vol)):
            yy = L[f"y_{side}"]
            m = fit(X[idx], yy[idx], X[dv], yy[dv], PR if tag != "B_noweight" else P0, name=f"{tag}/{side} n={len(idx):,}")
            s_dv, s_ho = m.predict(X[dv], num_iteration=m.best_iteration), m.predict(X[ho], num_iteration=m.best_iteration)
            scores[(tag, side)] = (s_dv, s_ho)
            res += ev(tag, side, s_dv, s_ho, L)
            pd.DataFrame(res).to_csv(OUT / "results.csv", index=False)

    # direction: combined fall vs rise scores (orig and C) and a dedicated direction model
    one = (base["y_fall"] != base["y_rise"])
    yd = base["y_fall"]
    dtr, ddv, dho = tr[one[tr]], dv[one[dv]], ho[one[ho]]
    md = fit(X[dtr], yd[dtr], X[ddv], yd[ddv], PR, name=f"R_direction n={len(dtr):,}")
    p_dv, p_ho = md.predict(X[dv], num_iteration=md.best_iteration), md.predict(X[ho], num_iteration=md.best_iteration)
    od, oh = one[dv], one[ho]
    drows = []
    cdv, cho = scores[("C_reg", "fall")][0] - scores[("C_reg", "rise")][0], scores[("C_reg", "fall")][1] - scores[("C_reg", "rise")][1]
    for tag, sd, sh in (("C_reg fall-rise", cdv, cho), ("R_direction", p_dv, p_ho)):
        r = {"model": tag, "dev_dir_auc": roc_auc_score(yd[dv][od], sd[od]), "ho_dir_auc": roc_auc_score(yd[ho][oh], sh[oh])}
        drows.append(r)
        log(f"direction {tag}: AUC on one-sided rows dev {r['dev_dir_auc']:.4f} holdout {r['ho_dir_auc']:.4f}")
    # trade test: vol gate from C (max of fall/rise score top 20% on dev) + direction model picks side, top q of |p-.5| on gated rows
    for side, sign in (("fall", 1), ("rise", -1)):
        gd = np.maximum(*[scores[("C_reg", s)][0] for s in ("fall", "rise")])
        gh = np.maximum(*[scores[("C_reg", s)][1] for s in ("fall", "rise")])
        gthr = np.quantile(gd, .8)
        sd = np.where(gd >= gthr, sign * (p_dv - .5), -1)
        sh = np.where(gh >= gthr, sign * (p_ho - .5), -1)
        res += ev("R_gate+dir", side, sd, sh, base)
    pd.DataFrame(res).to_csv(OUT / "results.csv", index=False)
    pd.DataFrame(drows).to_csv(OUT / "direction.csv", index=False)
    log(f"done -> {OUT}")


if __name__ == "__main__":
    main()
