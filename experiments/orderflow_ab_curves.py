"""Train / dev / holdout loss curves for the orderflow A/B models (experiments/orderflow_ab_test.py).

Same rows, label, split, seed and LightGBM parameters as the A/B test, but every model runs a fixed N_ROUNDS boosting
rounds while recording the L2 loss on train, dev (the early-stopping set) and holdout after each round. Because training
is deterministic, the curves up to the A/B early-stopping iteration are exactly the models that produced the reported
results; the dashed marker shows that iteration (results/orderflow_ab/model_<inst>.csv, best_iter).

Loss shown = L2 loss / L2 loss of a constant prediction (the train-mean target) on the same set, so 1.0 = no better
than predicting the average, < 1 = the model explains part of the vol-scaled return. Holdout is drawn for diagnosis
only; it was never used to choose anything.

Usage: .venv/Scripts/python -m experiments.orderflow_ab_curves [SP500|SOL ...]
Output: results/orderflow_ab/curves_<inst>.csv, results/orderflow_ab/loss_curves.html
"""
from __future__ import annotations

import gc
import html
import json
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from hftlab import config as C
from hftlab import dataset as D
from hftlab import svg
from hftlab.splits import assign, boundaries
from experiments.fwd_return_test import RUNS, LAT_MS, STALE_MS, TRAIN_STEP_MS, PRM, raw_book, asof
from experiments.orderflow_ab_test import of_columns

OUT = C.ROOT / "results" / "orderflow_ab"
HORIZONS = (30, 60, 300, 1200)
ARMS = ("base", "+of", "of")
ARM_NAME = {"base": "current features", "+of": "current + order flow", "of": "order flow only"}
N_ROUNDS = 400
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def run(inst):
    cfg = C.ExperimentConfig(**json.loads((C.RUNS_DIR / RUNS[inst] / "config.json").read_text()))
    man = D.prepare(cfg.dataset, log=lambda *_: None)
    data = D.load_dataset(man, 20, 1200, 1200, side="both", kind="touch")
    t = data["t"]
    Xb = data["X"].astype(np.float32)
    del data
    gc.collect()
    Xo = of_columns(cfg.dataset, t).astype(np.float32)
    arms = {"base": Xb.to_numpy(), "+of": np.hstack([Xb.to_numpy(), Xo.to_numpy()]),
            "of": np.hstack([Xo.to_numpy(), Xb[["rv_bps_w600"]].to_numpy()])}
    rv = Xb["rv_bps_w600"].to_numpy().astype(float)
    del Xb, Xo
    gc.collect()
    bt, bb, ba = raw_book(man)
    bm = (bb + ba) / 2
    k = np.maximum(np.searchsorted(bt, t + LAT_MS, side="left"), np.searchsorted(bt, t, side="right"))
    kc = np.clip(k, 0, len(bt) - 1)
    ent_ok = (k < len(bt)) & (bt[kc] - (t + LAT_MS) <= STALE_MS)
    te, mid_e = bt[kc], bm[kc]
    sp = cfg.split.model_copy(update={"mode": "chronological", "train_frac": .6, "val_frac": .2})
    parts = boundaries(man["period"]["start_ms"], man["period"]["end_ms"], sp)
    part, _ = assign(t, parts, max(HORIZONS) * 1000 + LAT_MS + STALE_MS, 60_000)
    tr_all, dv, ho = (np.flatnonzero(part == n) for n in ("train", "val", "test"))
    tr = tr_all[t[tr_all] % TRAIN_STEP_MS == 0]
    rv = np.where(np.isfinite(rv) & (rv > 0), rv, np.nanmedian(rv[tr]))
    rows = []
    for H in HORIZONS:
        jx, jxc = asof(bt, te + H * 1000)
        ok = ent_ok & (jx > k) & ((te + H * 1000) - bt[jxc] <= STALE_MS)
        ret = np.where(ok, np.log(bm[jxc] / mid_e) * 1e4, np.nan)
        z = np.clip(ret / (rv * np.sqrt(H / 3600)), -5, 5)
        a_tr, a_dv, a_ho = (ix[ok[ix]] for ix in (tr, dv, ho))
        mu = z[a_tr].mean()
        base_l2 = {s: float(np.mean((z[ix] - mu) ** 2)) for s, ix in (("train", a_tr), ("dev", a_dv), ("holdout", a_ho))}
        for arm, X in arms.items():
            dtr = lgb.Dataset(X[a_tr], z[a_tr], free_raw_data=False)
            sets = [dtr, lgb.Dataset(X[a_dv], z[a_dv], reference=dtr), lgb.Dataset(X[a_ho], z[a_ho], reference=dtr)]
            ev = {}
            lgb.train(PRM, dtr, N_ROUNDS, valid_sets=sets, valid_names=["train", "dev", "holdout"],
                      callbacks=[lgb.record_evaluation(ev)])
            curves = {s: np.array(ev[s]["l2"]) / base_l2[s] for s in ("train", "dev", "holdout")}
            for i in range(N_ROUNDS):
                rows.append({"inst": inst, "H": H, "arm": arm, "iter": i + 1,
                             **{f"{s}_rel": curves[s][i] for s in curves}, **{f"{s}_l2": ev[s]["l2"][i] for s in curves}})
            log(f"[{inst}] H={H}s {arm:>4}: rel loss @ argmin(dev)={int(np.argmin(curves['dev'])) + 1}: "
                f"train {curves['train'].min():.4f}  dev {curves['dev'].min():.4f}  holdout at that iter "
                f"{curves['holdout'][np.argmin(curves['dev'])]:.4f}  | final train {curves['train'][-1]:.4f} dev {curves['dev'][-1]:.4f}")
        pd.DataFrame(rows).to_csv(OUT / f"curves_{inst}.csv", index=False)


def report(insts):
    css = (".viz-root{font-family:system-ui,sans-serif;background:#fcfcfb;color:#0b0b0b;margin:16px}"
           "h2{margin:24px 0 4px}p{max-width:1000px;font-size:13px;color:#52514e}"
           ".grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px 16px;max-width:1500px}"
           ".fig{margin:0}.chart{width:100%;height:auto;font-size:10px}.ct{font-size:11px;font-weight:600;fill:#0b0b0b}"
           ".tk{fill:#52514e}.al{fill:#52514e}.legend{font-size:11px;color:#52514e;display:flex;gap:12px;margin:2px 0 0 56px}"
           ".legend i{display:inline-block;width:10px;height:3px;margin-right:4px;vertical-align:middle}"
           "table{border-collapse:collapse;font-size:12px;margin:6px 0}td,th{border:1px solid #e1e0d9;padding:3px 8px;text-align:right}")
    body = [f"<h1>Order-flow A/B: train / dev / holdout loss</h1>"
            "<p>LightGBM regression on the vol-scaled forward return (leak-free fresh-book label). Loss = L2 loss divided "
            "by the L2 loss of predicting the train-mean target on the same set: <b>1.0 = no better than predicting the "
            "average</b>, lower is better. Dashed marker = the iteration where early stopping on dev stopped the A/B model "
            "(the model whose results were reported). Training continues past it here only to show what happens. "
            "Holdout was never used for any choice.</p>"]
    for inst in insts:
        cv = pd.read_csv(OUT / f"curves_{inst}.csv")
        mb = pd.read_csv(OUT / f"model_{inst}.csv").set_index(["H", "arm"])["best_iter"]
        body.append(f"<h2>{html.escape(inst)}</h2><div class='grid'>")
        for H in HORIZONS:
            for arm in ARMS:
                c = cv[(cv.H == H) & (cv.arm == arm)]
                bi = int(mb.get((H, arm), 0))
                ser = [{"name": n, "x": c["iter"].tolist(), "y": c[f"{s}_rel"].tolist(), "color": col}
                       for n, s, col in (("train", "train", svg.SERIES[0]), ("dev (validation)", "dev", svg.SERIES[1]),
                                         ("holdout", "holdout", svg.SERIES[2]))]
                lo = float(np.nanmin(c[["train_rel", "dev_rel", "holdout_rel"]].to_numpy()))
                hi = float(np.nanmax(c[["dev_rel", "holdout_rel"]].to_numpy()))
                body.append(svg.line_chart(ser, f"{inst} H={H}s · {ARM_NAME[arm]}", xlabel="boosting iteration",
                                           ylabel="rel. L2 loss", w=480, h=230, hline=1.0,
                                           ylim=(min(lo, 1.0) - 0.002, max(hi, 1.0) + 0.002), vline=(bi, f"stop {bi}")))
        body.append("</div>")
    page = (f"<!doctype html><html><head><meta charset='utf-8'><title>loss curves</title><style>{css}</style></head>"
            f"<body class='viz-root'>{''.join(body)}</body></html>")
    (OUT / "loss_curves.html").write_text(page, encoding="utf-8")
    log(f"wrote {OUT / 'loss_curves.html'}")


if __name__ == "__main__":
    insts = sys.argv[1:] or ["SP500", "SOL"]
    for inst in insts:
        if inst != "--report":
            run(inst)
            gc.collect()
    report([i for i in ("SP500", "SOL") if (OUT / f"curves_{i}.csv").exists()])
