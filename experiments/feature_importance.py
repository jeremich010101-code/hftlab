"""Feature importance for the hftlab setup (validation data only; the test partition is never scored).

Setup mirrors the UI experiment: xyz:SP500, fall (short), bracket label 5 bps / stop 1x / H 600 s,
look-back 600 s, one decision every 60 s; dataset grid 30 s with every feature group incl. deep_book.
Model: LightGBM (fast, NaN-aware) trained on the purged chronological train partition, early-stopped on
validation.

Three measures, all on the VALIDATION partition:
  1. group permutation: shuffle all columns of a feature group together, measure AUC / logloss loss
     (handles correlated features inside a group, which split credit in per-feature measures)
  2. per-feature permutation (AUC drop, mean of R repeats) + LightGBM gain
  3. group ablation: retrain without the group (drop) and with only that group (solo)
Window-length view: per-feature permutation summed by window suffix (_w10 .. _w600, instant).

Usage: uv run python experiments/feature_importance.py [--step 30] [--repeats 3] [--out results/feature_importance]
"""
from __future__ import annotations

import argparse
import json
import re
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

GROUP_PATTERNS = [  # order matters: first match wins
    ("deep_book", r"^db_"),
    ("trades", r"^tr_"),
    ("mark", r"^(funding|basis|mid_vs_index|mark_|index_ret)"),
    ("oi", r"^oi_"),
    ("time", r"^(hour_|weekday|us_session)"),
    ("quote_ofi", r"^qofi_"),
    ("intensity", r"^(n_snap|n_l1chg)"),
    ("rise", r"^rise_"),
    ("returns", r"^(ret_bps|rv_bps)"),
    ("depth", r"^(obi_|depth_ratio|log_depth|bid_depth|ask_depth|bid_width|ask_width|slope_ratio|spread_bps_(mean|std))"),
    ("book", r"^(spread_|micro_bps|book_age|feed_lag|locked)"),
]


def group_of(col: str) -> str:
    for g, p in GROUP_PATTERNS:
        if re.match(p, col):
            return g
    return "other"


def window_of(col: str) -> str:
    m = re.search(r"_w(\d+)$", col)
    return f"w{m.group(1)}" if m else "instant"


def scores(y, p):
    return {"auc": roc_auc_score(y, p), "ap": average_precision_score(y, p), "logloss": log_loss(y, np.clip(p, 1e-7, 1 - 1e-7))}


def fit(Xtr, ytr, Xva, yva, seed=42):
    a = make_adapter("lightgbm", validate_params("lightgbm", {}), seed, "cpu")
    a.feature_names = list(Xtr.columns)
    a.fit(Xtr.values, ytr, Xva.values, yva, log=lambda *_: None)
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, default=30, help="dataset grid step (s)")
    ap.add_argument("--decision", type=int, default=60)
    ap.add_argument("--target", type=int, default=5)
    ap.add_argument("--horizon", type=int, default=600)
    ap.add_argument("--lookback", type=int, default=600)
    ap.add_argument("--side", default="fall")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default="results/feature_importance")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:7.0f}s] {m}", flush=True)

    dcfg = C.DatasetConfig(start="2026-04-09T00:00:00", end="2026-11-02T00:00:00", sample_step_s=a.step,
                           feature_groups=list(C.FEATURE_GROUPS), lookback_s=a.lookback, horizons_s=[a.horizon])
    man = D.prepare(dcfg, log=lambda m: log(m) if "cached" not in m else None)
    data = D.load_dataset(man, a.target, a.horizon, a.lookback, side=a.side, kind="bracket", stop_mult=1.0,
                          decision_step_s=a.decision)
    X, y, t = data["X"], data["y"].astype(int), data["t"]
    log(f"rows {len(y):,}, features {X.shape[1]}, prevalence {y.mean():.3%}")
    parts = boundaries(man["period"]["start_ms"], man["period"]["end_ms"], C.SplitConfig())
    part, _ = assign(t, parts, a.horizon * 1000, 60_000)
    tr, va = np.flatnonzero(part == "train"), np.flatnonzero(part == "val")
    log(f"train {len(tr):,} (pos {y[tr].mean():.3%})  val {len(va):,} (pos {y[va].mean():.3%})  test not used")
    Xtr, ytr, Xva, yva = X.iloc[tr], y[tr], X.iloc[va], y[va]

    model = fit(Xtr, ytr, Xva, yva)
    base = scores(yva, model.predict_score(Xva.values))
    log(f"full model val: {base}  best_iter {model.best_iter}")
    gain = model.feature_importance()
    cols = list(X.columns)
    groups = {}
    for c in cols:
        groups.setdefault(group_of(c), []).append(c)
    log("groups: " + ", ".join(f"{g}={len(v)}" for g, v in groups.items()))
    rng = np.random.default_rng(0)
    Xv = Xva.values.copy()

    def perm_drop(idx):
        d = []
        for _ in range(a.repeats):
            Xp = Xv.copy()
            perm = rng.permutation(len(Xp))
            Xp[:, idx] = Xv[perm][:, idx]
            s = scores(yva, model.predict_score(Xp))
            d.append((base["auc"] - s["auc"], base["ap"] - s["ap"], s["logloss"] - base["logloss"]))
        d = np.array(d)
        return {"auc_drop": d[:, 0].mean(), "auc_drop_sd": d[:, 0].std(), "ap_drop": d[:, 1].mean(), "logloss_rise": d[:, 2].mean()}

    # 1. group permutation
    grp_rows = []
    for g, cs in groups.items():
        r = perm_drop([cols.index(c) for c in cs])
        grp_rows.append({"group": g, "n_features": len(cs), **r})
        log(f"perm group {g:10s} auc_drop {r['auc_drop']:+.4f}")
    grp = pd.DataFrame(grp_rows).sort_values("auc_drop", ascending=False)

    # 2. per-feature permutation + gain
    feat_rows = []
    for i, c in enumerate(cols):
        r = perm_drop([i])
        feat_rows.append({"feature": c, "group": group_of(c), "window": window_of(c), "gain": gain.get(c, 0.0), **r})
    feat = pd.DataFrame(feat_rows)
    feat["gain_share"] = feat["gain"] / feat["gain"].sum()
    feat = feat.sort_values("auc_drop", ascending=False)
    log("per-feature permutation done")
    win = feat.groupby("window").agg(n=("feature", "size"), auc_drop_sum=("auc_drop", "sum"), gain_share=("gain_share", "sum"))
    order = ["instant"] + [f"w{w}" for w in C.windows_for(a.lookback)]
    win = win.reindex([w for w in order if w in win.index])

    # 3. group ablation (retrain)
    abl = []
    for g, cs in groups.items():
        keep = [c for c in cols if c not in cs]
        m1 = fit(Xtr[keep], ytr, Xva[keep], yva)
        s1 = scores(yva, m1.predict_score(Xva[keep].values))
        m2 = fit(Xtr[cs], ytr, Xva[cs], yva)
        s2 = scores(yva, m2.predict_score(Xva[cs].values))
        abl.append({"group": g, "n_features": len(cs), "auc_without": s1["auc"], "auc_change_if_dropped": s1["auc"] - base["auc"],
                    "ap_without": s1["ap"], "auc_only_this_group": s2["auc"], "ap_only_this_group": s2["ap"]})
        log(f"ablation {g:10s} drop -> auc {s1['auc']:.4f} ({s1['auc'] - base['auc']:+.4f})   solo -> auc {s2['auc']:.4f}")
    abl = pd.DataFrame(abl).sort_values("auc_change_if_dropped")

    grp.to_csv(out / "group_permutation.csv", index=False)
    feat.to_csv(out / "feature_permutation.csv", index=False)
    win.to_csv(out / "window_importance.csv")
    abl.to_csv(out / "group_ablation.csv", index=False)
    summary = {"setup": vars(a), "rows": int(len(y)), "train": int(len(tr)), "val": int(len(va)), "features": len(cols),
               "prevalence_val": float(yva.mean()), "full_model_val": base, "best_iter": int(model.best_iter),
               "n_features_auc_drop_gt_0.001": int((feat["auc_drop"] > 0.001).sum()),
               "n_features_auc_drop_le_0": int((feat["auc_drop"] <= 0).sum()), "dataset_id": man["dataset_id"],
               "seconds": round(time.time() - t0)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    pd.set_option("display.width", 200)
    print("\n== full model (validation)", base)
    print("\n== group permutation\n", grp.round(4).to_string(index=False))
    print("\n== group ablation\n", abl.round(4).to_string(index=False))
    print("\n== window length\n", win.round(4).to_string())
    print("\n== top 30 features\n", feat.head(30)[["feature", "group", "auc_drop", "auc_drop_sd", "gain_share"]].round(4).to_string(index=False))
    print("\n== bottom 15 features\n", feat.tail(15)[["feature", "group", "auc_drop", "gain_share"]].round(5).to_string(index=False))
    log(f"done -> {out}")


if __name__ == "__main__":
    main()
