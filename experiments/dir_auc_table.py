"""Direction AUC + top-q gross for SP500 / BTC / ETH / SOL at H = 10, 30, 60, 300, 600, 1200 s, on one protocol.

Reuses experiments/more_data_test.py unchanged (leak-free forward-return label, 15 s grid, fixed dev/holdout):
  crypto: pooled BTC+ETH+SOL long history (arm C), lgb31, all features, scored on each symbol's own holdout
  SP500 : long history from 2026-04-09 (arm D_sp_long), lgb31, all features
Gross = mean side * mid return of non-overlapping top-|pred| trades (q = 2% and 0.5%, threshold from dev).

Usage: .venv/Scripts/python -m experiments.dir_auc_table
Output: results/dir_auc_table/results.csv
"""
from __future__ import annotations

import gc

from hftlab import config as C
from experiments import more_data_test as T

T.HORIZONS = (10, 30, 60, 300, 600, 1200)
T.OUT = C.ROOT / "results" / "dir_auc_table"
T.OUT.mkdir(parents=True, exist_ok=True)


def run():
    syms = {n: T.load_symbol(f"{n}_long", "crypto") for n in ("SOL", "BTC", "ETH")}
    cols = [c for c in syms["SOL"]["cols"] if all(c in s["cols"] for s in syms.values())]
    for s in syms.values():
        if s["cols"] != cols:
            s["X"] = T.xsel(s, slice(None), cols)
            s["cols"] = cols
    for H in T.HORIZONS:
        trs = [(s, T.rows_for(s, "train", H)) for s in syms.values()]
        ev = {"dev": [(s, T.rows_for(s, "dev", H)) for s in syms.values()],
              "ho": [(s, T.rows_for(s, "ho", H)) for s in syms.values()]}
        p, it, n = T.fit_predict("lgb31", cols, trs, H, ev)
        for i, s in enumerate(syms.values()):
            T.score("C_pooled", s["inst"], s, H, p["dev"][i], ev["dev"][i][1], p["ho"][i], ev["ho"][i][1], "lgb31", it, n, "all")
        gc.collect()
    del syms
    gc.collect()
    sp = T.load_symbol("SP500_long", "sp500")
    for H in T.HORIZONS:
        dv, ho = T.rows_for(sp, "dev", H), T.rows_for(sp, "ho", H)
        p, it, n = T.fit_predict("lgb31", sp["cols"], [(sp, T.rows_for(sp, "train", H))], H, {"dev": [(sp, dv)], "ho": [(sp, ho)]})
        T.score("D_sp_long", "SP500", sp, H, p["dev"][0], dv, p["ho"][0], ho, "lgb31", it, n, "all")
    T.log(f"done -> {T.OUT}")


if __name__ == "__main__":
    run()
