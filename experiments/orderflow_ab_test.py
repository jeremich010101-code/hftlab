"""A/B: do the new order-flow features (volume profile POC / VA / HVN / LVN, footprint imbalances, CVD + divergence)
add leak-free predictive skill on top of the existing feature set?

Same strategy-free, fresh-book label and protocol as experiments/fwd_return_test.py (see memory fwd-return-label-test):
  ret_H from the first raw snapshot after t + 500 ms to + H, vol-scaled target, LightGBM regression, chronological
  60/20/20 split, purged; holdout IC, daily IC t-stat, direction AUC, top-quantile taker trades (spread + 2 x fee).
Arms (identical rows, split, seed, hyper-parameters):
  base   feature set of the reference run (RUNS in fwd_return_test.py)
  +of    base + every of_* column (prepared as a separate orderflow-only dataset and joined on t)
  of     of_* columns + rv_bps_w600 only (does order flow alone carry direction skill?)
Also: single-feature fresh-label IC of each of_* column on holdout (top 15 by |IC|).

Usage: .venv/Scripts/python -m experiments.orderflow_ab_test [SP500|SOL ...] [--h 30,60,300,1200]
Output: results/orderflow_ab/{model,trades,singles}_<inst>.csv, run.log (stdout)
"""
from __future__ import annotations

import gc
import json
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from hftlab import config as C
from hftlab import dataset as D
from hftlab.splits import assign, boundaries
from experiments.fwd_return_test import RUNS, LAT_MS, STALE_MS, TRAIN_STEP_MS, PRM, raw_book, asof, seq_take, daily_ic

OUT = C.ROOT / "results" / "orderflow_ab"
OUT.mkdir(parents=True, exist_ok=True)
QS = (0.02, 0.005)
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def of_columns(base_ds: C.DatasetConfig, t: np.ndarray) -> pd.DataFrame:
    cfg = base_ds.model_copy(update={"feature_groups": ["orderflow"]})
    t1 = time.time()
    man = D.prepare(cfg, log=lambda m: log(m) if ("WARNING" in m or m.startswith("[prepare] dataset")) else None,
                    progress=lambda f, m: log(f"  orderflow prep {f:.0%} {m}") if int(f * 1000) % 100 == 0 else None)
    log(f"orderflow dataset {cfg.dataset_id()} ready in {time.time() - t1:.0f}s")
    fdir = C.PREP_DIR / "features" / man["keys"]["features"]
    cols = [c for c in man["feature_windows"] if c.startswith("of_")]
    fe = pl.concat([pl.read_parquet(fdir / f"{d}.parquet", columns=["t"] + cols) for d in man["days"]])
    j = pl.DataFrame({"t": t}).join(fe, on="t", how="left", maintain_order="left")
    assert j.height == len(t)
    return j.drop("t").to_pandas()


def run(inst, horizons):
    cfg = C.ExperimentConfig(**json.loads((C.RUNS_DIR / RUNS[inst] / "config.json").read_text()))
    fee = float(cfg.backtest.fees.taker_bps if cfg.backtest.fees.taker_bps is not None else C.INSTRUMENTS[cfg.dataset.instrument]["fee_bps"])
    man = D.prepare(cfg.dataset, log=lambda *_: None)
    data = D.load_dataset(man, 20, 1200, 1200, side="both", kind="touch")
    base_cols = list(data["feature_names"])
    t, bid0, ask0 = data["t"], data["bid"], data["ask"]
    Xb = data["X"].astype(np.float32)
    del data
    gc.collect()
    Xo = of_columns(cfg.dataset, t).astype(np.float32)
    of_cols = list(Xo.columns)
    log(f"[{inst}] rows {len(t):,}; base {len(base_cols)} cols, orderflow {len(of_cols)} cols; NaN share of "
        f"{np.isnan(Xo.to_numpy()).mean():.3f}")
    arms = {"base": Xb.to_numpy(), "+of": np.hstack([Xb.to_numpy(), Xo.to_numpy()]),
            "of": np.hstack([Xo.to_numpy(), Xb[["rv_bps_w600"]].to_numpy()])}
    names = {"base": base_cols, "+of": base_cols + of_cols, "of": of_cols + ["rv_bps_w600"]}
    rv = Xb["rv_bps_w600"].to_numpy().astype(float)
    del Xb
    gc.collect()

    bt, bb, ba = raw_book(man)
    bm = (bb + ba) / 2
    k = np.maximum(np.searchsorted(bt, t + LAT_MS, side="left"), np.searchsorted(bt, t, side="right"))
    kc = np.clip(k, 0, len(bt) - 1)
    ent_ok = (k < len(bt)) & (bt[kc] - (t + LAT_MS) <= STALE_MS)
    te, mid_e, bid_e, ask_e = bt[kc], bm[kc], bb[kc], ba[kc]
    sp = cfg.split.model_copy(update={"mode": "chronological", "train_frac": .6, "val_frac": .2})
    parts = boundaries(man["period"]["start_ms"], man["period"]["end_ms"], sp)
    part, _ = assign(t, parts, max(horizons) * 1000 + LAT_MS + STALE_MS, 60_000)
    tr_all, dv, ho = (np.flatnonzero(part == n) for n in ("train", "val", "test"))
    tr = tr_all[t[tr_all] % TRAIN_STEP_MS == 0]
    day = t // 86_400_000
    rv = np.where(np.isfinite(rv) & (rv > 0), rv, np.nanmedian(rv[tr]))
    log(f"[{inst}] split train {len(tr):,} dev {len(dv):,} holdout {len(ho):,}; fee {fee} bps/side")

    rows, trades, singles = [], [], []
    for H in horizons:
        jx, jxc = asof(bt, te + H * 1000)
        ok = ent_ok & (jx > k) & ((te + H * 1000) - bt[jxc] <= STALE_MS)
        ret = np.where(ok, np.log(bm[jxc] / mid_e) * 1e4, np.nan)
        tk_long, tk_short = (bb[jxc] - ask_e) / mid_e * 1e4, (bid_e - ba[jxc]) / mid_e * 1e4
        z = np.clip(ret / (rv * np.sqrt(H / 3600)), -5, 5)
        a_tr, a_dv, a_ho = (ix[ok[ix]] for ix in (tr, dv, ho))
        for c in of_cols:
            v = Xo[c].to_numpy()[a_ho].astype(float)
            f = np.isfinite(v)
            if f.sum() > 1000 and np.nanstd(v[f]) > 0:
                singles.append({"inst": inst, "H": H, "feature": c, "coverage": float(f.mean()),
                                "ic_fresh": spearmanr(v[f], ret[a_ho][f]).statistic,
                                "ic_dev": spearmanr(Xo[c].to_numpy()[a_dv][np.isfinite(Xo[c].to_numpy()[a_dv])],
                                                    ret[a_dv][np.isfinite(Xo[c].to_numpy()[a_dv])]).statistic})
        sg = pd.DataFrame([s for s in singles if s["H"] == H]).assign(a=lambda d: d.ic_fresh.abs()).sort_values("a", ascending=False)
        log(f"[{inst}] H={H}s top single of_* holdout IC (dev): " +
            "; ".join(f"{r.feature} {r.ic_fresh:+.3f} ({r.ic_dev:+.3f})" for r in sg.head(6).itertuples()))
        for arm, X in arms.items():
            m = lgb.train(PRM, lgb.Dataset(X[a_tr], z[a_tr]), 2000, valid_sets=[lgb.Dataset(X[a_dv], z[a_dv])],
                          callbacks=[lgb.early_stopping(100, verbose=False)])
            p_dv, p_ho = m.predict(X[a_dv], num_iteration=m.best_iteration), m.predict(X[a_ho], num_iteration=m.best_iteration)
            mv_dv, mv_ho = ret[a_dv] != 0, ret[a_ho] != 0
            di = daily_ic(day[a_ho], p_ho, ret[a_ho])
            imp = pd.Series(m.feature_importance("gain"), index=names[arm])
            of_share = float(imp[[c for c in names[arm] if c.startswith("of_")]].sum() / max(imp.sum(), 1e-12))
            top = imp.sort_values(ascending=False)
            r = {"inst": inst, "H": H, "arm": arm, "n_features": X.shape[1], "best_iter": m.best_iteration,
                 "dev_ic": spearmanr(p_dv, ret[a_dv]).statistic, "ho_ic": spearmanr(p_ho, ret[a_ho]).statistic,
                 "ho_ic_day_mean": di[0], "ho_ic_day_t": di[1], "ho_ic_day_pos": di[2],
                 "dev_dir_auc": roc_auc_score(ret[a_dv][mv_dv] > 0, p_dv[mv_dv]),
                 "ho_dir_auc": roc_auc_score(ret[a_ho][mv_ho] > 0, p_ho[mv_ho]),
                 "of_gain_share": of_share, "top_features": ", ".join(top.index[:6])}
            rows.append(r)
            msg = []
            conf_dv = np.abs(p_dv)
            for q in QS:
                thr = np.quantile(conf_dv, 1 - q)
                for seg, ix, p in (("dev", a_dv, p_dv), ("ho", a_ho, p_ho)):
                    s = np.abs(p) >= thr
                    tk = seq_take(te[ix], te[ix] + H * 1000, s)
                    side = np.sign(p[tk])
                    g = side * ret[ix][tk]
                    tkr = np.where(side > 0, tk_long[ix][tk], tk_short[ix][tk])
                    trades.append({"inst": inst, "H": H, "arm": arm, "top_q": q, "seg": seg, "n_trades": len(tk),
                                   "hit": float((g > 0).mean()) if len(tk) else np.nan,
                                   "gross_mid_bps": float(g.mean()) if len(tk) else np.nan,
                                   "gross_mid_se": float(g.std(ddof=1) / np.sqrt(len(tk))) if len(tk) > 1 else np.nan,
                                   "taker_net_bps": float(tkr.mean() - 2 * fee) if len(tk) else np.nan})
                tq = trades[-1]
                msg.append(f"top{q:.1%} n={tq['n_trades']} gross {tq['gross_mid_bps']:+.2f}±{tq['gross_mid_se']:.2f} net {tq['taker_net_bps']:+.2f}")
            log(f"[{inst}] H={H}s {arm:>4}: IC dev {r['dev_ic']:+.4f} ho {r['ho_ic']:+.4f} (daily t={di[1]:.1f}) dirAUC ho "
                f"{r['ho_dir_auc']:.4f} | of gain {of_share:.0%} | " + " | ".join(msg) + f" | top {', '.join(top.index[:4])}")
        pd.DataFrame(rows).to_csv(OUT / f"model_{inst}.csv", index=False)
        pd.DataFrame(trades).to_csv(OUT / f"trades_{inst}.csv", index=False)
        pd.DataFrame(singles).to_csv(OUT / f"singles_{inst}.csv", index=False)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--h")]
    hs = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--h=")), "30,60,300,1200")
    for inst in (args or ["SP500", "SOL"]):
        run(inst, [int(x) for x in hs.split(",")])
        gc.collect()
    log(f"done -> {OUT}")
