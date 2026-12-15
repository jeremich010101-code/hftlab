"""Permutation feature importance for a finished hftlab LSTM run (validation partition only; test is never scored).

The LSTM sees two inputs: the tabular feature vector (concatenated to the last hidden state) and a past-only
sequence of 12 channels + mask. The saved run is rebuilt from `model/model.pt` + `model/pre.json` with the same
dataset, split and sequence normalisation (fit_end = end of train), and its raw scores are checked against the run's
predictions.parquet before anything is measured.

Importance = drop in validation metric when one input is shuffled across rows (model fixed, no retraining):
  * tabular feature: shuffle that column
  * sequence channel: swap that channel's whole 120-step window between rows
  * groups: shuffle all members together (handles correlated features splitting credit)
Metrics: ROC AUC on the bracket label, and "direction AUC" = AUC restricted to rows where the bracket was hit
(take-profit vs stop; timeouts excluded), which measures direction skill rather than "will it move at all".

Usage: .venv/Scripts/python experiments/feature_importance_lstm.py [--run exp_...] [--n 120000] [--repeats 3]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import torch
from sklearn.metrics import log_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments.feature_importance import group_of, window_of  # noqa: E402
from hftlab import config as C  # noqa: E402
from hftlab import dataset as D  # noqa: E402
from hftlab.models import Preprocessor, make_adapter  # noqa: E402
from hftlab.nets import SEQ_CHANNELS  # noqa: E402
from hftlab.splits import assign, boundaries  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="exp_20261105_201016_9c2347")
    ap.add_argument("--n", type=int, default=120_000, help="validation rows sampled (0 = all)")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default="results/feature_importance_lstm")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:7.0f}s] {m}", flush=True)

    rdir = C.RUNS_DIR / a.run
    res = json.loads((rdir / "result.json").read_text())
    cfg = C.ExperimentConfig(**res["config"])
    assert cfg.model.type in ("lstm", "gru"), cfg.model.type
    man = D.prepare(cfg.dataset, log=lambda m: None)
    data = D.load_dataset(man, cfg.label.target_bps, cfg.label.horizon_s, cfg.lookback_s, side=cfg.label.side,
                          kind=cfg.label.kind, stop_mult=cfg.label.stop_mult, decision_step_s=cfg.decision_step_s)
    X, y, t = data["X"], data["y"].astype(int), data["t"]
    assert list(X.columns) == res["features"], "feature list differs from the run"
    parts = boundaries(man["period"]["start_ms"], man["period"]["end_ms"], cfg.split)
    part, _ = assign(t, parts, cfg.label.horizon_s * 1000, cfg.split.embargo_s * 1000)
    va = np.flatnonzero(part == "val")
    log(f"rows {len(y):,}  val {len(va):,}  features {X.shape[1]}  seq channels {len(SEQ_CHANNELS)}")

    rng = np.random.default_rng(0)
    if a.n and a.n < len(va):
        va = np.sort(rng.choice(va, a.n, replace=False))
    yv = y[va]
    out_side = data.get("out_rise" if cfg.label.side == "rise" else "out_fall")
    hit = np.isin(out_side[va], (0, 1)) if out_side is not None else None   # 0 tp, 1 sl, 2 timeout

    # ---- rebuild the trained network
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ad = make_adapter(cfg.model.type, cfg.model.params, cfg.model.seed, dev)
    grid = D.load_sequence_grid(man)
    ad.bind_sequences(grid["t"].to_numpy(), grid.select(SEQ_CHANNELS).to_numpy(), grid["mask"].to_numpy(),
                      cfg.lookback_s, man["seq_resolution_s"], parts[0].end)
    pre = Preprocessor.from_state(json.loads((rdir / "model" / "pre.json").read_text()))
    net = ad._build(X.shape[1]).to(dev)
    net.load_state_dict(torch.load(rdir / "model" / "model.pt", map_location=dev))
    net.eval()

    Xt = torch.from_numpy(pre.transform(X.values[va])).to(dev)
    S = torch.from_numpy(ad.seq.windows(ad.seq.end_index(t[va]))).to(dev)       # [N, T, C+1]
    log(f"tensors on {dev}: tab {tuple(Xt.shape)}, seq {tuple(S.shape)} ({S.numel() * 4 / 2**30:.2f} GB)")

    @torch.no_grad()
    def predict(xt, s):
        o = np.empty(len(xt), np.float32)
        for i in range(0, len(xt), 8192):
            o[i:i + 8192] = torch.sigmoid(net(xt[i:i + 8192], s[i:i + 8192])).float().cpu().numpy()
        return o

    # ---- reproduction check against saved raw scores
    p0 = predict(Xt, S)
    saved = pl.read_parquet(rdir / "predictions.parquet", columns=["t", "score_model_raw"]).to_pandas().set_index("t")["score_model_raw"]
    ref = saved.reindex(t[va]).to_numpy()
    err = np.nanmax(np.abs(ref - p0))
    log(f"reproduction: max |score - saved| = {err:.2e}")
    assert err < 1e-3, "rebuilt model does not reproduce the run's scores"

    def metrics(p):
        m = {"auc": roc_auc_score(yv, p), "logloss": log_loss(yv, np.clip(p, 1e-7, 1 - 1e-7))}
        if hit is not None:
            m["dir_auc"] = roc_auc_score(yv[hit], p[hit])
        return m

    base = metrics(p0)
    log(f"base val: {base}  (hit rows {hit.mean():.1%}, P(tp|hit) {yv[hit].mean():.3f})")

    n_seq = len(SEQ_CHANNELS)

    def perm(tab_idx=(), seq_idx=()):
        d = []
        for _ in range(a.repeats):
            pi = torch.from_numpy(rng.permutation(len(Xt))).to(dev)
            xp, sp = Xt, S
            if len(tab_idx):
                xp = Xt.clone()
                ti = torch.as_tensor(list(tab_idx), device=dev)
                xp[:, ti] = Xt[pi][:, ti]
            if len(seq_idx):
                sp = S.clone()
                si = torch.as_tensor(list(seq_idx), device=dev)
                sp[:, :, si] = S[pi][:, :, si]
            m = metrics(predict(xp, sp))
            d.append([base["auc"] - m["auc"], m["logloss"] - base["logloss"], base.get("dir_auc", np.nan) - m.get("dir_auc", np.nan)])
            del xp, sp
        d = np.array(d)
        return {"auc_drop": d[:, 0].mean(), "auc_drop_sd": d[:, 0].std(), "logloss_rise": d[:, 1].mean(),
                "dir_auc_drop": d[:, 2].mean(), "dir_auc_drop_sd": d[:, 2].std()}

    cols = list(X.columns)
    rows = []
    tp = time.time()
    for i, c in enumerate(cols):
        rows.append({"feature": c, "input": "tabular", "group": group_of(c), "window": window_of(c), **perm(tab_idx=[i])})
        if i == 0:
            log(f"one feature ({a.repeats} repeats) takes {time.time() - tp:.1f}s -> ~{(time.time() - tp) * (len(cols) + n_seq + 20) / 60:.0f} min total")
    for j, c in enumerate(SEQ_CHANNELS):
        rows.append({"feature": f"seq:{c}", "input": "sequence", "group": "sequence", "window": "seq", **perm(seq_idx=[j])})
    feat = pd.DataFrame(rows).sort_values("auc_drop", ascending=False)
    log("per-input permutation done")

    groups = {}
    for i, c in enumerate(cols):
        groups.setdefault(group_of(c), []).append(i)
    grp = [{"group": f"tab:{g}", "n_inputs": len(ix), **perm(tab_idx=ix)} for g, ix in groups.items()]
    grp.append({"group": "seq: all channels", "n_inputs": n_seq + 1, **perm(seq_idx=range(n_seq + 1))})
    grp.append({"group": "tab: all features", "n_inputs": len(cols), **perm(tab_idx=range(len(cols)))})
    grp = pd.DataFrame(grp).sort_values("auc_drop", ascending=False)
    win = feat[feat.input == "tabular"].groupby("window").agg(n=("feature", "size"), auc_drop_sum=("auc_drop", "sum"),
                                                              dir_auc_drop_sum=("dir_auc_drop", "sum"))

    feat.to_csv(out / "feature_permutation.csv", index=False)
    grp.to_csv(out / "group_permutation.csv", index=False)
    win.to_csv(out / "window_importance.csv")
    summary = {"run": a.run, "config": res["config"]["label"] | {"lookback_s": cfg.lookback_s, "model": cfg.model.type},
               "val_rows_sampled": int(len(va)), "repeats": a.repeats, "base_val": base, "reproduction_max_err": float(err),
               "hit_frac": float(hit.mean()) if hit is not None else None,
               "p_tp_given_hit": float(yv[hit].mean()) if hit is not None else None, "seconds": round(time.time() - t0)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    pd.set_option("display.width", 200)
    print("\n== base", base)
    print("\n== groups\n", grp.round(4).to_string(index=False))
    print("\n== top 30\n", feat.head(30).round(4).to_string(index=False))
    print("\n== window\n", win.round(4).to_string())
    log(f"done -> {out}")


if __name__ == "__main__":
    main()
