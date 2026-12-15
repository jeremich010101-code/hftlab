"""Charts for experiments/feature_importance_lstm.py output.

Usage: .venv/Scripts/python experiments/plot_feature_importance_lstm.py [--dir results/feature_importance_lstm] [--top 30]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
COL = {"tabular": "#2a78d6", "sequence": "#eb6834"}   # categorical slots 1-2 (reference palette)


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, length=0, labelsize=9)
    ax.grid(axis="x", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.axvline(0, color=MUTED, lw=1)


def bars(ax, df, col, sd, title, xlabel):
    y = range(len(df))[::-1]
    ax.barh(list(y), df[col], height=0.62, color=[COL[i] for i in df["input"]], xerr=df[sd],
            error_kw={"ecolor": MUTED, "elinewidth": 1, "capsize": 0})
    ax.set_yticks(list(y))
    ax.set_yticklabels(df["feature"], fontsize=9, color=INK)
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=8)
    ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    style(ax)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/feature_importance_lstm")
    ap.add_argument("--top", type=int, default=30)
    a = ap.parse_args()
    d = Path(a.dir)
    feat = pd.read_csv(d / "feature_permutation.csv")
    grp = pd.read_csv(d / "group_permutation.csv")
    s = json.loads((d / "summary.json").read_text())
    b = s["base_val"]
    lab = s["config"]
    sub = (f"{s['run']} · LSTM · {lab['side']} bracket {lab['target_bps']} bps, H {lab['horizon_s']} s, look-back {lab['lookback_s']} s · "
           f"validation {s['val_rows_sampled']:,} rows, {s['repeats']} shuffles · base AUC {b['auc']:.3f}, direction AUC {b['dir_auc']:.3f}")

    top = feat.sort_values("auc_drop", ascending=False).head(a.top)
    topd = feat.sort_values("dir_auc_drop", ascending=False).head(a.top)
    fig, axes = plt.subplots(1, 2, figsize=(15, 0.28 * a.top + 2.2), facecolor=SURFACE)
    bars(axes[0], top, "auc_drop", "auc_drop_sd", "Ranked by bracket-label AUC drop", "AUC drop when shuffled (higher = more important)")
    bars(axes[1], topd, "dir_auc_drop", "dir_auc_drop_sd", "Ranked by direction AUC drop (TP vs stop, timeouts excluded)", "direction AUC drop when shuffled")
    h = [plt.Rectangle((0, 0), 1, 1, color=COL[k]) for k in COL]
    fig.legend(h, ["tabular feature", "LSTM sequence channel"], loc="upper right", frameon=False, fontsize=9, labelcolor=INK2, ncol=2)
    fig.suptitle(f"LSTM permutation importance — top {a.top} of {len(feat)} inputs", x=0.01, ha="left", fontsize=13, color=INK)
    fig.text(0.01, 0.955 - 0.1 / (0.28 * a.top + 2.2), sub, fontsize=8.5, color=INK2, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(d / "lstm_feature_importance.png", dpi=130, facecolor=SURFACE)

    g = grp.sort_values("auc_drop", ascending=False).copy()
    g["feature"] = g["group"] + " (" + g["n_inputs"].astype(str) + ")"
    g["input"] = g["group"].map(lambda x: "sequence" if x.startswith("seq") else "tabular")
    fig, axes = plt.subplots(1, 2, figsize=(14, 0.36 * len(g) + 2.2), sharey=True, facecolor=SURFACE)
    bars(axes[0], g, "auc_drop", "auc_drop_sd", "Bracket-label AUC drop (group shuffled together)", "AUC drop")
    bars(axes[1], g, "dir_auc_drop", "dir_auc_drop_sd", "Direction AUC drop", "AUC drop")
    fig.legend(h, ["tabular group", "sequence input"], loc="upper right", frameon=False, fontsize=9, labelcolor=INK2, ncol=2)
    fig.suptitle("LSTM permutation importance by feature group", x=0.01, ha="left", fontsize=13, color=INK)
    fig.text(0.01, 0.955 - 0.1 / (0.36 * len(g) + 2.2), sub, fontsize=8.5, color=INK2, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(d / "lstm_group_importance.png", dpi=130, facecolor=SURFACE)
    print("wrote", d / "lstm_feature_importance.png", d / "lstm_group_importance.png")


if __name__ == "__main__":
    main()
