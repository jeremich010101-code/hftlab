"""Model-capacity sweep for the long look-ahead horizons (300 s, 1200 s), where the A/B models (31 leaves, 1000 rows per leaf,
lr 0.05) early-stopped at iteration 1-7 and had ~0 holdout IC. Question: is that overfitting (fixable with a smaller /
more regularised model) or the absence of learnable signal?

Same rows, leak-free fresh-book label, vol-scaled target, chronological 60/20/20 split, purging and seed as
experiments/orderflow_ab_test.py. Arms: base (current features) and +of (current + order flow).
Models
  LightGBM grid: num_leaves {3, 7, 15, 31} x min_data_in_leaf {1000, 20000}, plus "tiny" (3 leaves, 50000 per leaf,
                 lambda_l2 100, feature_fraction 0.3). lr 0.02, early stopping on dev L2 (patience 100, max 2000).
  Ridge          standardised features (train median impute, train mean/std, clip +-5), alpha {1e1, 1e3, 1e5, 1e7}.
Selection: per (inst, H, arm) the configuration with the highest DEV IC is the honest pick; its holdout numbers are
the result. The full grid's holdout numbers are written too, but choosing on them would be selection on the test set.

Usage: .venv/Scripts/python -m experiments.capacity_sweep [SP500|SOL ...]
Output: results/capacity_sweep/grid_<inst>.csv, run.log (stdout)
"""
from __future__ import annotations

import gc
import json
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score

from hftlab import config as C
from hftlab import dataset as D
from hftlab.splits import assign, boundaries
from experiments.fwd_return_test import RUNS, LAT_MS, STALE_MS, TRAIN_STEP_MS, PRM, raw_book, asof, seq_take, daily_ic
from experiments.orderflow_ab_test import of_columns

OUT = C.ROOT / "results" / "capacity_sweep"
OUT.mkdir(parents=True, exist_ok=True)
HORIZONS = (300, 1200)
QS = (0.02, 0.005)
LGB_GRID = [{"name": f"L{L}_m{m}", "num_leaves": L, "min_data_in_leaf": m} for L in (3, 7, 15, 31) for m in (1000, 20000)] + \
           [{"name": "tiny", "num_leaves": 3, "min_data_in_leaf": 50000, "lambda_l2": 100, "feature_fraction": 0.3}]
RIDGE_ALPHAS = (1e1, 1e3, 1e5, 1e7)
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def standardise(X, tr):
    med = np.nanmedian(X[tr], axis=0)
    Z = np.where(np.isfinite(X), X, med)
    mu, sd = Z[tr].mean(0), Z[tr].std(0)
    sd[sd == 0] = 1
    return np.clip((Z - mu) / sd, -5, 5).astype(np.float32)


def run(inst):
    cfg = C.ExperimentConfig(**json.loads((C.RUNS_DIR / RUNS[inst] / "config.json").read_text()))
    fee = float(cfg.backtest.fees.taker_bps if cfg.backtest.fees.taker_bps is not None else C.INSTRUMENTS[cfg.dataset.instrument]["fee_bps"])
    man = D.prepare(cfg.dataset, log=lambda *_: None)
    data = D.load_dataset(man, 20, 1200, 1200, side="both", kind="touch")
    t = data["t"]
    Xb = data["X"].astype(np.float32)
    del data
    gc.collect()
    Xo = of_columns(cfg.dataset, t).astype(np.float32)
    arms = {"base": Xb.to_numpy(), "+of": np.hstack([Xb.to_numpy(), Xo.to_numpy()])}
    rv = Xb["rv_bps_w600"].to_numpy().astype(float)
    del Xb, Xo
    gc.collect()
    bt, bb, ba = raw_book(man)
    bm = (bb + ba) / 2
    k = np.maximum(np.searchsorted(bt, t + LAT_MS, side="left"), np.searchsorted(bt, t, side="right"))
    kc = np.clip(k, 0, len(bt) - 1)
    ent_ok = (k < len(bt)) & (bt[kc] - (t + LAT_MS) <= STALE_MS)
    te, mid_e, bid_e, ask_e = bt[kc], bm[kc], bb[kc], ba[kc]
    sp = cfg.split.model_copy(update={"mode": "chronological", "train_frac": .6, "val_frac": .2})
    parts = boundaries(man["period"]["start_ms"], man["period"]["end_ms"], sp)
    part, _ = assign(t, parts, max(HORIZONS) * 1000 + LAT_MS + STALE_MS, 60_000)
    tr_all, dv, ho = (np.flatnonzero(part == n) for n in ("train", "val", "test"))
    tr = tr_all[t[tr_all] % TRAIN_STEP_MS == 0]
    day = t // 86_400_000
    rv = np.where(np.isfinite(rv) & (rv > 0), rv, np.nanmedian(rv[tr]))
    log(f"[{inst}] train {len(tr):,} dev {len(dv):,} holdout {len(ho):,}; fee {fee}")
    rows = []
    for H in HORIZONS:
        jx, jxc = asof(bt, te + H * 1000)
        ok = ent_ok & (jx > k) & ((te + H * 1000) - bt[jxc] <= STALE_MS)
        ret = np.where(ok, np.log(bm[jxc] / mid_e) * 1e4, np.nan)
        tk_long, tk_short = (bb[jxc] - ask_e) / mid_e * 1e4, (bid_e - ba[jxc]) / mid_e * 1e4
        z = np.clip(ret / (rv * np.sqrt(H / 3600)), -5, 5)
        a_tr, a_dv, a_ho = (ix[ok[ix]] for ix in (tr, dv, ho))
        mu = z[a_tr].mean()
        l2c = {s: float(np.mean((z[ix] - mu) ** 2)) for s, ix in (("dev", a_dv), ("ho", a_ho))}

        def evaluate(arm, model, cfg_name, p_dv, p_ho, best_iter, extra=None):
            mv_dv, mv_ho = ret[a_dv] != 0, ret[a_ho] != 0
            di = daily_ic(day[a_ho], p_ho, ret[a_ho])
            r = {"inst": inst, "H": H, "arm": arm, "model": model, "config": cfg_name, "best_iter": best_iter,
                 "dev_ic": spearmanr(p_dv, ret[a_dv]).statistic, "ho_ic": spearmanr(p_ho, ret[a_ho]).statistic,
                 "ho_ic_day_t": di[1], "ho_ic_day_pos": di[2],
                 "dev_rel_l2": float(np.mean((z[a_dv] - p_dv) ** 2) / l2c["dev"]),
                 "ho_rel_l2": float(np.mean((z[a_ho] - p_ho) ** 2) / l2c["ho"]),
                 "dev_dir_auc": roc_auc_score(ret[a_dv][mv_dv] > 0, p_dv[mv_dv]),
                 "ho_dir_auc": roc_auc_score(ret[a_ho][mv_ho] > 0, p_ho[mv_ho])} | (extra or {})
            for q in QS:
                thr = np.quantile(np.abs(p_dv), 1 - q)
                for seg, ix, p in (("dev", a_dv, p_dv), ("ho", a_ho, p_ho)):
                    s = np.abs(p) >= thr
                    tk = seq_take(te[ix], te[ix] + H * 1000, s)
                    side = np.sign(p[tk])
                    g = side * ret[ix][tk]
                    tkr = np.where(side > 0, tk_long[ix][tk], tk_short[ix][tk])
                    r[f"{seg}_q{q}_n"] = len(tk)
                    r[f"{seg}_q{q}_gross"] = float(g.mean()) if len(tk) else np.nan
                    r[f"{seg}_q{q}_se"] = float(g.std(ddof=1) / np.sqrt(len(tk))) if len(tk) > 1 else np.nan
                    r[f"{seg}_q{q}_net"] = float(tkr.mean() - 2 * fee) if len(tk) else np.nan
            rows.append(r)
            log(f"[{inst}] H={H}s {arm:>4} {model:>5} {cfg_name:>10}: iter {best_iter:>4} | IC dev {r['dev_ic']:+.4f} ho {r['ho_ic']:+.4f} "
                f"(t={di[1]:+.1f}) | rel L2 dev {r['dev_rel_l2']:.4f} ho {r['ho_rel_l2']:.4f} | ho top0.5% n={r['ho_q0.005_n']} "
                f"gross {r['ho_q0.005_gross']:+.2f}±{r['ho_q0.005_se']:.2f} net {r['ho_q0.005_net']:+.2f}")

        for arm, X in arms.items():
            dtr = lgb.Dataset(X[a_tr], z[a_tr], free_raw_data=False)
            ddv = lgb.Dataset(X[a_dv], z[a_dv], reference=dtr)
            for g in LGB_GRID:
                prm = PRM | {"learning_rate": 0.02} | {k2: v for k2, v in g.items() if k2 != "name"}
                m = lgb.train(prm, dtr, 2000, valid_sets=[ddv], callbacks=[lgb.early_stopping(100, verbose=False)])
                bi = max(m.best_iteration, 1)
                evaluate(arm, "lgb", g["name"], m.predict(X[a_dv], num_iteration=bi), m.predict(X[a_ho], num_iteration=bi), bi,
                         {"num_leaves": g["num_leaves"], "min_data_in_leaf": g["min_data_in_leaf"]})
            del dtr, ddv
            Z = standardise(X, a_tr)
            for a in RIDGE_ALPHAS:
                rm = Ridge(alpha=a).fit(Z[a_tr], z[a_tr])
                evaluate(arm, "ridge", f"a{a:.0e}", rm.predict(Z[a_dv]), rm.predict(Z[a_ho]), 0)
            del Z
            gc.collect()
            pd.DataFrame(rows).to_csv(OUT / f"grid_{inst}.csv", index=False)
        g = pd.DataFrame([r for r in rows if r["H"] == H])
        for arm in arms:
            ga = g[g.arm == arm]
            pick = ga.loc[ga.dev_ic.idxmax()]
            log(f"[{inst}] H={H}s {arm}: DEV-SELECTED {pick.model} {pick.config} -> holdout IC {pick.ho_ic:+.4f} (t={pick.ho_ic_day_t:+.1f}), "
                f"top0.5% gross {pick['ho_q0.005_gross']:+.2f}±{pick['ho_q0.005_se']:.2f} net {pick['ho_q0.005_net']:+.2f} | "
                f"grid holdout IC range {ga.ho_ic.min():+.4f}..{ga.ho_ic.max():+.4f}")


if __name__ == "__main__":
    for inst in (sys.argv[1:] or ["SP500", "SOL"]):
        run(inst)
        gc.collect()
    log(f"done -> {OUT}")
