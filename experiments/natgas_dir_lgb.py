"""LightGBM 3-class direction model on xyz:NATGAS (dataset: experiments/natgas_dir_dataset.py).

Classes: 0 = fall (mid reaches ref * exp(-d) first), 1 = time exit (neither within H), 2 = rise (mirror of fall).
Tasks: H = 15 / 30 / 60 s  x  d = 1.2 bps (maker + taker round trip) / 1.8 bps (taker + taker).

Split: chronological 60 / 20 / 20 by UTC day (hftlab.splits); a row is purged when its label window plus a 60 s
embargo crosses the next boundary. Early stopping on validation multi_logloss; thresholds are chosen on validation;
test is scored once.

Model metrics (per split): multi_logloss and skill = 1 - ll / ll_prior (train class priors), accuracy, move AUC
(score 1 - p_time vs barrier hit), direction AUC (score p_rise - p_fall on rows where a barrier was hit), fraction of
test days with direction AUC > 0.5, confusion matrix, gain importance.

Trading check (test; validation in the csv as well), side = sign(p_rise - p_fall), trade when |p_rise - p_fall| is in
the top q of validation scores, every signal counted (overlapping) and one-position-at-a-time:
  gross_bracket  mid return of the bracket the label describes: +-d at the barrier (trade-detected hits use
                 trade price -/+ half spread), mid at t + H for time exits
  gross_hold     mid return holding to t + H
  net_tt         taker in + taker out: gross_bracket - ref spread - 1.8 bps (both ends cross half the spread)
  net_mt_ub      maker in + taker out: gross_bracket - 1.2 bps; the passive entry earns half the spread and the taker
                 exit pays it back. UPPER BOUND: it assumes every passive order fills at the touch with no adverse
                 selection (on BTC/ETH/SOL filled orders were ~2 bps worse than all signals).
All returns are measured from the first book the order could trade against (no stale-book leak).

Usage: .venv/Scripts/python -u -m experiments.natgas_dir_lgb [--h 15,30,60] [--d 1.2,1.8] [--train-step 1]
Output: results/natgas_dir/ metrics.csv, trades.csv, importance_h<H>_d<d>.csv, preds_h<H>_d<d>.parquet, run.log
"""
from __future__ import annotations

import argparse
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score

from hftlab.config import SplitConfig
from hftlab.splits import assign, boundaries
from experiments.natgas_dir_dataset import OUT, GAP_MS

EMBARGO_MS = 60_000
QS = (0.10, 0.05, 0.02, 0.01, 0.005)
FEE_TT, FEE_MT = 1.8, 1.2
META = ("t", "t_ref", "ref_mid", "ref_spread_bps", "day")
PRM = {"objective": "multiclass", "num_class": 3, "metric": "multi_logloss", "learning_rate": 0.03,
       "num_leaves": 31, "min_data_in_leaf": 2000, "feature_fraction": 0.5, "bagging_fraction": 0.7,
       "bagging_freq": 1, "lambda_l2": 10.0, "max_bin": 255, "seed": 42, "deterministic": True,
       "num_threads": 0, "verbose": -1}
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def ll(y, p):
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1))))


def auc(y, s):
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else np.nan


def model_metrics(y, p, prior):
    hit = y != 1
    s = p[:, 2] - p[:, 0]
    l0 = ll(y, np.tile(prior, (len(y), 1)))
    l1 = ll(y, p)
    return {"n": len(y), "ll": l1, "ll_prior": l0, "skill": 1 - l1 / l0, "acc": float((p.argmax(1) == y).mean()),
            "acc_prior": float((y == prior.argmax()).mean()), "move_auc": auc(hit.astype(int), 1 - p[:, 1]),
            "dir_auc": auc((y[hit] == 2).astype(int), s[hit]),
            "p_fall": float((y == 0).mean()), "p_time": float((y == 1).mean()), "p_rise": float((y == 2).mean())}


def one_position(t, side, hold_ms):
    """Greedy: take a signal only after the previous position (held for hold_ms[i]) has closed."""
    keep = np.zeros(len(t), bool)
    free = -1
    for i in np.flatnonzero(side != 0):
        if t[i] >= free:
            keep[i] = True
            free = t[i] + hold_ms[i]
    return keep


def trade_rows(df, p, tag, H, thr_by_q, split):
    y = df[f"y_{tag}"].to_numpy()
    s = p[:, 2] - p[:, 0]
    rx, rend = df[f"rx_{tag}"].to_numpy(np.float64), df[f"rend_h{H}"].to_numpy(np.float64)
    hold = df[f"th_{tag}"].to_numpy(np.int64)
    spr = df.ref_spread_bps.to_numpy(np.float64)
    t = df.t_ref.to_numpy(np.int64)
    days = df.day.to_numpy()
    out = []
    for q, thr in thr_by_q.items():
        side = np.where(np.abs(s) >= thr, np.sign(s), 0).astype(int)
        for mode in ("all", "one_pos"):
            m = side != 0
            if mode == "one_pos":
                m = one_position(t, side, hold)
            if m.sum() == 0:
                out.append({"split": split, "q": q, "mode": mode, "n": 0})
                continue
            sd = side[m]
            gb, gh = sd * rx[m], sd * rend[m]
            ntt, nmt = gb - spr[m] - FEE_TT, gb - FEE_MT
            yy = y[m]
            win = np.where(sd > 0, yy == 2, yy == 0)
            loss = np.where(sd > 0, yy == 0, yy == 2)
            dmean = pd.Series(ntt).groupby(days[m]).mean()
            out.append({"split": split, "q": q, "mode": mode, "n": int(m.sum()), "thr": thr,
                        "long_share": float((sd > 0).mean()), "tp": float(win.mean()), "sl": float(loss.mean()),
                        "time": float((yy == 1).mean()), "gross_bracket": gb.mean(), "gross_hold": gh.mean(),
                        "spread": spr[m].mean(), "net_tt": ntt.mean(), "net_mt_ub": nmt.mean(),
                        "net_tt_se_day": float(dmean.std(ddof=1) / np.sqrt(len(dmean))) if len(dmean) > 1 else np.nan,
                        "days": len(dmean), "days_net_tt_pos": float((dmean > 0).mean())})
    return out


def run_task(df, feats, H, d, train_step):
    tag = f"h{H}_d{int(round(d * 10))}"
    y_all = df[f"y_{tag}"].to_numpy()
    parts = boundaries(int(df.t.min()), int(df.t.max()) + 1, SplitConfig())
    sp, purged = assign(df.t.to_numpy(np.int64), parts, H * 1000 + GAP_MS, EMBARGO_MS)
    sp = np.where(y_all >= 0, sp, "")
    idx = {k: np.flatnonzero(sp == k) for k in ("train", "val", "test")}
    idx["train"] = idx["train"][::train_step]
    log(f"{tag}: train {len(idx['train']):,}  val {len(idx['val']):,}  test {len(idx['test']):,}  "
        f"bounds {[p.as_dict()['start'][:10] for p in parts]}  purged {purged}")
    X = df[feats]
    dtr = lgb.Dataset(X.iloc[idx["train"]], y_all[idx["train"]], free_raw_data=False)
    dva = lgb.Dataset(X.iloc[idx["val"]], y_all[idx["val"]], reference=dtr, free_raw_data=False)
    ev = {}
    bst = lgb.train(PRM, dtr, 5000, valid_sets=[dtr, dva], valid_names=["train", "val"],
                    callbacks=[lgb.early_stopping(150, verbose=False), lgb.record_evaluation(ev),
                               lgb.log_evaluation(0)])
    log(f"{tag}: best_iter {bst.best_iteration}")
    prior = np.bincount(y_all[idx["train"]], minlength=3) / len(idx["train"])
    P, rows = {}, []
    for k in ("train", "val", "test"):
        P[k] = bst.predict(X.iloc[idx[k]], num_iteration=bst.best_iteration)
        m = model_metrics(y_all[idx[k]], P[k], prior)
        rows.append({"task": tag, "H": H, "d": d, "split": k, "best_iter": bst.best_iteration, **m})
    # per-day direction AUC on test
    te = df.iloc[idx["test"]]
    yt, st = y_all[idx["test"]], P["test"][:, 2] - P["test"][:, 0]
    day_auc = {}
    tdays = te.day.to_numpy()
    for dd in np.unique(tdays):
        g = np.flatnonzero((tdays == dd) & (yt != 1))
        if g.size > 50:
            day_auc[dd] = auc((yt[g] == 2).astype(int), st[g])
    day_auc = pd.Series(day_auc, dtype=float).dropna()
    rows[-1]["test_days_dir_auc_gt_half"] = float((day_auc > 0.5).mean())
    rows[-1]["test_day_dir_auc_mean"] = float(day_auc.mean())
    cm = confusion_matrix(yt, P["test"].argmax(1), labels=[0, 1, 2])
    rows[-1]["confusion_test"] = json.dumps(cm.tolist())
    # thresholds from validation
    sv = np.abs(P["val"][:, 2] - P["val"][:, 0])
    thr_by_q = {q: float(np.quantile(sv, 1 - q)) for q in QS}
    trades = []
    for k in ("val", "test"):
        for r in trade_rows(df.iloc[idx[k]], P[k], tag, H, thr_by_q, k):
            trades.append({"task": tag, "H": H, "d": d, **r})
    imp = pd.DataFrame({"feature": feats, "gain": bst.feature_importance("gain")})
    imp["share"] = imp.gain / imp.gain.sum()
    imp.sort_values("gain", ascending=False).to_csv(OUT / f"importance_{tag}.csv", index=False)
    pr = pd.DataFrame({"t_ref": te.t_ref.to_numpy(), "y": yt, "p_fall": P["test"][:, 0], "p_time": P["test"][:, 1],
                       "p_rise": P["test"][:, 2]})
    pr.to_parquet(OUT / f"preds_{tag}.parquet", index=False)
    pd.DataFrame({"train": ev["train"]["multi_logloss"], "val": ev["val"]["multi_logloss"]}).to_csv(
        OUT / f"curve_{tag}.csv", index_label="iter")
    top = imp.sort_values("gain", ascending=False).head(8)
    log(f"{tag}: top features " + ", ".join(f"{f} {s:.3f}" for f, s in zip(top.feature, top.share)))
    return rows, trades


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h", default="15,30,60")
    ap.add_argument("--d", default="1.2,1.8")
    ap.add_argument("--train-step", type=int, default=1, help="use every n-th training row")
    a = ap.parse_args()
    df = pd.read_parquet(OUT / "dataset.parquet")
    feats = [c for c in df.columns if c not in META and not c.startswith(("y_", "th_", "rx_", "rend_"))]
    log(f"dataset {len(df):,} rows, {df.day.nunique()} days {df.day.min()}..{df.day.max()}, {len(feats)} features")
    rows, trades = [], []
    for H in (int(x) for x in a.h.split(",")):
        for d in (float(x) for x in a.d.split(",")):
            r, t = run_task(df, feats, H, d, a.train_step)
            rows += r
            trades += t
            pd.DataFrame(rows).to_csv(OUT / "metrics.csv", index=False)
            pd.DataFrame(trades).to_csv(OUT / "trades.csv", index=False)
    m = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    log("model metrics\n" + m[["task", "split", "n", "skill", "acc", "acc_prior", "move_auc", "dir_auc",
                               "p_fall", "p_time", "p_rise"]].round(4).to_string(index=False))
    log("test days with dir AUC > 0.5\n" + m[m.split == "test"][["task", "test_days_dir_auc_gt_half",
                                                                  "test_day_dir_auc_mean"]].round(3).to_string(index=False))
    tr = pd.DataFrame(trades)
    tr = tr[tr.n > 0]
    log("test trades (net_mt_ub = optimistic maker-entry upper bound)\n" + tr[tr.split == "test"][
        ["task", "q", "mode", "n", "tp", "sl", "time", "gross_bracket", "gross_hold", "spread", "net_tt",
         "net_mt_ub", "net_tt_se_day", "days_net_tt_pos"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
