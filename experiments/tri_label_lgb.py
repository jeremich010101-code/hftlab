"""LightGBM multiclass on the 3-class bracket label (experiments/tri_label_dataset.py). No backtest.

Tasks (each at H = 900 and 1200 s):
  crypto_d20     pooled BTC + ETH + SOL, d = 20 bps for every coin
  crypto_scaled  pooled, d = BTC 15 / ETH 20 / SOL 25 bps (target ~ proportional to each coin's volatility)
  sp500_d5       xyz:SP500, d = 5 bps
Classes: 0 = down first (y -1), 1 = time exit (y 0), 2 = up first (y +1). Pooled models get a `sym_id` categorical feature.
Split: chronological 60 / 20 / 20 of each task's period (day-aligned), purged: a row is dropped if t + H + 30.5 s + 60 s
  embargo crosses the next boundary. Test is evaluated once at the end, never used for any choice.
Steps per task:
  1. reference fit (fixed moderate params) on all features -> gain importance on train; feature set = top-K by train gain,
     K chosen by validation multi_logloss among {all, 200, 120, 60}
  2. random search (N trials) over tree / regularisation params, lr 0.05, early stopping 100 on val multi_logloss;
     tuning rows: train subsample (every 2nd 30 s row), full val
  3. final refit of the best params with lr 0.02 on all train rows, early stopping on val
Reported: multi_logloss train / val / test vs the class-prior baseline (train priors), skill = 1 - ll / ll_prior,
  accuracy, move AUC (score 1 - p_time vs hit), direction AUC (score p_up / (p_up + p_down) on rows where a barrier was hit),
  per coin for pooled tasks, plus top features.

Usage: .venv/Scripts/python -u -m experiments.tri_label_lgb [--trials 30] [--tasks crypto_d20,crypto_scaled,sp500_d5] [--h 900,1200]
Output: results/tri_label/ metrics.csv, trials.csv, best_params.json, importance_<task>_h<H>.csv, preds_<task>_h<H>.parquet,
  curves_<task>_h<H>.csv, run.log (stdout)
"""
from __future__ import annotations

import argparse
import gc
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import roc_auc_score

from hftlab import config as C
from hftlab.splits import assign, boundaries

OUT = C.ROOT / "results" / "tri_label"
SYMS = ("BTC", "ETH", "SOL")
TASKS = {"crypto_d20": {"syms": SYMS, "d": {"BTC": 20, "ETH": 20, "SOL": 20}},
         "crypto_scaled": {"syms": SYMS, "d": {"BTC": 15, "ETH": 20, "SOL": 25}},
         "sp500_d5": {"syms": ("SP500",), "d": {"SP500": 5}}}
META = {"t", "t_entry", "mid_entry", "spread_bps", "sym"}
PURGE_EXTRA_MS = 30_500
EMB_MS = 60_000
REF = {"objective": "multiclass", "num_class": 3, "metric": "multi_logloss", "learning_rate": 0.05, "num_leaves": 31,
       "min_child_samples": 1000, "feature_fraction": 0.5, "bagging_fraction": 0.7, "bagging_freq": 1, "lambda_l2": 10.0,
       "verbose": -1, "num_threads": 0, "seed": 42, "feature_pre_filter": False, "max_bin": 255}
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def load(task, H):
    spec = TASKS[task]
    frames = []
    for s in spec["syms"]:
        df = pl.read_parquet(OUT / f"dataset_{s}.parquet")
        y = df[f"y_d{spec['d'][s]}_h{H}"]
        drop = [c for c in df.columns if c.startswith(("y_d", "t_hit_d", "r_end_h"))]
        frames.append(df.drop(drop).with_columns(y.alias("y"), pl.lit(SYMS.index(s) if s in SYMS else 0).cast(pl.Float32).alias("sym_id")))
    df = pl.concat(frames, how="diagonal_relaxed").sort("t")
    feats = [c for c in df.columns if c not in META | {"y"}]
    if len(spec["syms"]) == 1:
        feats.remove("sym_id")
    return df, feats


def split(df, H):
    t = df["t"].to_numpy()
    parts = boundaries(int(t.min()), int(t.max()) + 1, C.SplitConfig())
    part, _ = assign(t, parts, H * 1000 + PURGE_EXTRA_MS, EMB_MS)
    return part, parts


def ll(y, p):
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1))))


def scores(y, p, prior):
    """y in {0 down, 1 time, 2 up}; p (n, 3)."""
    l0 = ll(y, np.tile(prior, (len(y), 1)))
    l1 = ll(y, p)
    hit = y != 1
    r = {"n": len(y), "logloss": l1, "logloss_prior": l0, "skill": 1 - l1 / l0, "acc": float((p.argmax(1) == y).mean()),
         "acc_majority": float((y == np.argmax(prior)).mean()),
         "share_down": float((y == 0).mean()), "share_time": float((y == 1).mean()), "share_up": float((y == 2).mean())}
    r["move_auc"] = roc_auc_score(hit, 1 - p[:, 1]) if 0 < hit.mean() < 1 else np.nan
    if hit.sum() > 100 and 0 < (y[hit] == 2).mean() < 1:
        r["dir_auc"] = roc_auc_score(y[hit] == 2, p[hit, 2] / (p[hit, 2] + p[hit, 0]))
        # direction AUC among the 10 % most confident "will move" rows (where a bracket trade would be taken)
        top = hit & (1 - p[:, 1] >= np.quantile(1 - p[:, 1], 0.9))
        r["dir_auc_top10move"] = roc_auc_score(y[top] == 2, p[top, 2] / (p[top, 2] + p[top, 0])) if top.sum() > 100 and 0 < (y[top] == 2).mean() < 1 else np.nan
    return r


def fit(prm, dtr, dva, rounds=5000, es=100, curves=None):
    ev = {}
    cb = [lgb.early_stopping(es, verbose=False), lgb.record_evaluation(ev)]
    m = lgb.train(prm, dtr, rounds, valid_sets=[dtr, dva], valid_names=["train", "val"], callbacks=cb)
    if curves is not None:
        curves.update(ev)
    return m, ev["train"]["multi_logloss"][m.best_iteration - 1], ev["val"]["multi_logloss"][m.best_iteration - 1]


def sample_params(rng):
    return {"num_leaves": int(np.exp(rng.uniform(np.log(7), np.log(255)))),
            "max_depth": int(rng.choice([-1, -1, 4, 6, 8, 10, 12])),
            "min_child_samples": int(np.exp(rng.uniform(np.log(50), np.log(20000)))),
            "feature_fraction": float(rng.uniform(0.15, 0.9)),
            "bagging_fraction": float(rng.uniform(0.3, 0.95)),
            "lambda_l2": float(np.exp(rng.uniform(np.log(0.01), np.log(300)))),
            "lambda_l1": float(rng.choice([0.0, 0.0, np.exp(rng.uniform(np.log(0.01), np.log(30)))])),
            "min_gain_to_split": float(rng.choice([0.0, 0.0, np.exp(rng.uniform(np.log(0.001), np.log(1)))])),
            "extra_trees": bool(rng.random() < 0.25),
            "path_smooth": float(rng.choice([0.0, np.exp(rng.uniform(np.log(1), np.log(1000)))]))}


def run_task(task, H, n_trials, rng):
    tag = f"{task}_h{H}"
    df, feats = load(task, H)
    part, parts = split(df, H)
    y = (df["y"].to_numpy().astype(np.int64) + 1)
    X = df.select(feats).to_numpy().astype(np.float32)
    sym = df["sym"].to_numpy()
    df = df.select("t", "sym")
    gc.collect()
    tr, va, te = (np.flatnonzero(part == n) for n in ("train", "val", "test"))
    prior = np.bincount(y[tr], minlength=3) / len(tr)
    log(f"[{tag}] {len(df):,} rows, {len(feats)} features; train {len(tr):,} val {len(va):,} test {len(te):,}; "
        f"periods " + " | ".join(f"{p.name} {pd.Timestamp(p.start, unit='ms'):%Y-%m-%d}..{pd.Timestamp(p.end, unit='ms'):%Y-%m-%d}" for p in parts)
        + f"; train prior down/time/up {prior.round(3)}")
    cat = ["sym_id"] if "sym_id" in feats else []

    def dsets(cols, rows_tr):
        ix = [feats.index(c) for c in cols]
        c_cat = [c for c in cat if c in cols]
        dtr = lgb.Dataset(X[np.ix_(rows_tr, ix)], y[rows_tr], feature_name=cols, categorical_feature=c_cat or "auto",
                          params={"max_bin": 255, "feature_pre_filter": False}, free_raw_data=True)
        dva = lgb.Dataset(X[np.ix_(va, ix)], y[va], reference=dtr, free_raw_data=True)
        return dtr, dva

    # ---- 1. reference fit + feature-set choice
    tr_tune = tr[::2]
    dtr, dva = dsets(feats, tr_tune)
    m, l_tr, l_va = fit(REF, dtr, dva)
    imp = pd.Series(m.feature_importance("gain"), index=feats).sort_values(ascending=False)
    imp.rename("gain").to_csv(OUT / f"importance_ref_{tag}.csv")
    fsel = {"all": (feats, l_tr, l_va, m.best_iteration)}
    log(f"[{tag}] ref all {len(feats)}: train {l_tr:.5f} val {l_va:.5f} (iter {m.best_iteration}); "
        f"zero-gain features {(imp == 0).sum()}; top: {', '.join(imp.index[:8])}")
    for K in (200, 120, 60):
        if K >= len(feats):
            continue
        cols = list(imp.index[:K])
        cols = cols + [c for c in cat if c not in cols]
        dtr, dva = dsets(cols, tr_tune)
        mk, a, b = fit(REF, dtr, dva)
        fsel[f"top{K}"] = (cols, a, b, mk.best_iteration)
        log(f"[{tag}] ref top{K}: train {a:.5f} val {b:.5f} (iter {mk.best_iteration})")
    best_fs = min(fsel, key=lambda k: fsel[k][2])
    cols = fsel[best_fs][0]
    log(f"[{tag}] feature set -> {best_fs} ({len(cols)} features)")
    del dtr, dva
    gc.collect()

    # ---- 2. random search
    dtr, dva = dsets(cols, tr_tune)
    trials = [{"task": task, "H": H, "trial": -1, "train_ll": fsel[best_fs][1], "val_ll": fsel[best_fs][2],
               "best_iter": fsel[best_fs][3], **{k: REF[k] for k in ("num_leaves", "min_child_samples", "feature_fraction", "bagging_fraction", "lambda_l2")}}]
    best = (fsel[best_fs][2], {})
    for i in range(n_trials):
        sp = sample_params(rng)
        prm = REF | sp
        t1 = time.time()
        m, a, b = fit(prm, dtr, dva)
        trials.append({"task": task, "H": H, "trial": i, "train_ll": a, "val_ll": b, "best_iter": m.best_iteration,
                       "sec": round(time.time() - t1, 1), **sp})
        if b < best[0]:
            best = (b, sp)
        log(f"[{tag}] trial {i:2d}: train {a:.5f} val {b:.5f} gap {b - a:+.5f} iter {m.best_iteration:4d} "
            f"({time.time() - t1:.0f}s) leaves {sp['num_leaves']} depth {sp['max_depth']} mcs {sp['min_child_samples']} "
            f"ff {sp['feature_fraction']:.2f} bf {sp['bagging_fraction']:.2f} l2 {sp['lambda_l2']:.2g} l1 {sp['lambda_l1']:.2g} "
            f"xt {sp['extra_trees']}{'  *' if best[1] is sp else ''}")
    del dtr, dva
    gc.collect()

    # ---- 3. final refit: best params, lr 0.02, all train rows
    prm = REF | best[1] | {"learning_rate": 0.02}
    dtr, dva = dsets(cols, tr)
    curves = {}
    m, a, b = fit(prm, dtr, dva, rounds=20000, es=200, curves=curves)
    pd.DataFrame({"iter": np.arange(1, len(curves["train"]["multi_logloss"]) + 1), "train": curves["train"]["multi_logloss"],
                  "val": curves["val"]["multi_logloss"]}).to_csv(OUT / f"curves_{tag}.csv", index=False)
    log(f"[{tag}] FINAL lr .02: train {a:.5f} val {b:.5f} iter {m.best_iteration}")
    ix = [feats.index(c) for c in cols]
    imp = pd.Series(m.feature_importance("gain"), index=cols).sort_values(ascending=False)
    (imp / imp.sum()).rename("gain_share").to_csv(OUT / f"importance_{tag}.csv")
    rows = []
    preds = {}
    for seg, rr in (("train", tr), ("val", va), ("test", te)):
        p = m.predict(X[np.ix_(rr, ix)], num_iteration=m.best_iteration)
        preds[seg] = (rr, p)
        groups = [("all", np.ones(len(rr), bool))] + ([(s, sym[rr] == s) for s in SYMS] if len(TASKS[task]["syms"]) > 1 else [])
        for g, msk in groups:
            if msk.sum() == 0:
                continue
            r = {"task": task, "H": H, "segment": seg, "group": g, "feature_set": best_fs, "n_features": len(cols),
                 "best_iter": m.best_iteration, **scores(y[rr][msk], p[msk], prior)}
            rows.append(r)
    for r in rows:
        if r["group"] == "all" or r["segment"] != "train":
            log(f"[{tag}] {r['segment']:5s} {r['group']:4s} n {r['n']:>9,} ll {r['logloss']:.5f} prior {r['logloss_prior']:.5f} "
                f"skill {r['skill']:+.4f} acc {r['acc']:.3f} (maj {r['acc_majority']:.3f}) move AUC {r['move_auc']:.3f} "
                f"dir AUC {r.get('dir_auc', np.nan):.3f} dir AUC top10% move {r.get('dir_auc_top10move', np.nan):.3f} "
                f"shares d/t/u {r['share_down']:.3f}/{r['share_time']:.3f}/{r['share_up']:.3f}")
    log(f"[{tag}] top features: " + ", ".join(f"{k} {v / imp.sum():.3f}" for k, v in imp.head(12).items()))
    pr = []
    for seg, (rr, p) in preds.items():
        if seg == "train":
            continue
        pr.append(pl.DataFrame({"t": df["t"].to_numpy()[rr], "sym": sym[rr], "segment": seg, "y": (y[rr] - 1).astype(np.int8),
                                "p_down": p[:, 0].astype(np.float32), "p_time": p[:, 1].astype(np.float32), "p_up": p[:, 2].astype(np.float32)}))
    pl.concat(pr).write_parquet(OUT / f"preds_{tag}.parquet")
    return rows, trials, {"params": prm, "best_iter": m.best_iteration, "feature_set": best_fs, "features": cols}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--h", default="900,1200")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    rng = np.random.default_rng(7)
    allm, allt, bestp = [], [], {}
    bp = OUT / f"best_params{"_" + a.tag if a.tag else ""}.json"
    for task in a.tasks.split(","):
        for H in map(int, a.h.split(",")):
            m, t, b = run_task(task, H, a.trials, rng)
            allm += m
            allt += t
            bestp[f"{task}_h{H}"] = b
            # write after every task so partial results survive
            for name, rows in (("metrics", allm), ("trials", allt)):
                name = f"{name}_{a.tag}" if a.tag else name
                pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False)
            bp.write_text(json.dumps(bestp, indent=1, default=str))
            gc.collect()
    log("done")
