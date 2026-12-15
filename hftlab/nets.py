"""PyTorch models: MLP (tabular) and LSTM / GRU / temporal ResNet / Transformer (sequence + tabular).

Sequence input (past-only): the prepared base grid has one row every `seq_resolution_s` seconds with
the as-of book state (and trade / quote-flow sums over the preceding step). For a decision at t the
window is the `seq_len` grid points g_k <= t ending at the LAST grid point <= t, sampled every
`seq_stride` points, so seq_len = lookback_s / (resolution * stride). Steps whose book is stale or
missing are masked: values set to 0 after normalisation and a mask channel = 0. Channel
normalisation statistics are computed from grid points before the end of the training partition only.

Checkpoints: after each epoch the model, optimizer, epoch and best state are saved to
`checkpoint.pt`. A rerun with `resume=True` continues from the last completed epoch (genuine resume).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .models import Adapter, Preprocessor

SEQ_CHANNELS = ["ret_bps", "spread_bps", "micro_bps", "obi_l1", "obi_l5", "log_depth", "qofi", "tr_signed_vol", "tr_count", "age_s", "mid_vs_index_bps", "oi_chg_bps"]


class SeqContext:
    def __init__(self, grid_t: np.ndarray, values: np.ndarray, mask: np.ndarray, seq_len: int, stride: int, fit_end_ms: int):
        self.t = grid_t
        self.seq_len, self.stride = seq_len, stride
        fit = grid_t < fit_end_ms
        v = values.astype(np.float64)
        v[~mask] = np.nan
        with np.errstate(all="ignore"):
            mu = np.nanmean(v[fit], 0)
            sd = np.nanstd(v[fit], 0)
        mu = np.where(np.isfinite(mu), mu, 0)
        sd = np.where(np.isfinite(sd) & (sd > 1e-9), sd, 1)
        z = np.clip((v - mu) / sd, -10, 10)
        z = np.nan_to_num(z, nan=0.0)
        self.arr = np.concatenate([z, mask[:, None].astype(np.float64)], 1).astype(np.float32)
        self.stats = {"mu": mu.tolist(), "sd": sd.tolist()}

    def end_index(self, t: np.ndarray) -> np.ndarray:
        return np.searchsorted(self.t, t, side="right") - 1

    def windows(self, end_idx: np.ndarray) -> np.ndarray:
        offs = np.arange(-(self.seq_len - 1) * self.stride, 1, self.stride)
        ix = end_idx[:, None] + offs[None, :]
        out = self.arr[np.clip(ix, 0, None)]
        out[ix < 0] = 0.0
        return out


class MLP(nn.Module):
    def __init__(self, n_in, hidden, act, dropout):
        super().__init__()
        A = {"relu": nn.ReLU, "gelu": nn.GELU, "tanh": nn.Tanh}[act]
        layers, d = [], n_in
        for h in hidden:
            layers += [nn.Linear(d, h), A(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x, seq=None):
        return self.net(x).squeeze(-1)


class RNNNet(nn.Module):
    def __init__(self, kind, n_ch, n_tab, hidden, layers, dropout):
        super().__init__()
        R = nn.LSTM if kind == "lstm" else nn.GRU
        self.rnn = R(n_ch, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Linear(hidden + n_tab, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1))

    def forward(self, x, seq):
        o, _ = self.rnn(seq)
        return self.head(torch.cat([o[:, -1], x], 1)).squeeze(-1)


class ResBlock(nn.Module):
    def __init__(self, c, k, dropout):
        super().__init__()
        self.b = nn.Sequential(nn.Conv1d(c, c, k, padding=k // 2), nn.BatchNorm1d(c), nn.ReLU(), nn.Dropout(dropout),
                               nn.Conv1d(c, c, k, padding=k // 2), nn.BatchNorm1d(c))

    def forward(self, x):
        return torch.relu(x + self.b(x))


class ResNet1D(nn.Module):
    def __init__(self, n_ch, n_tab, channels, blocks, k, dropout):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(n_ch, channels, k, padding=k // 2), nn.BatchNorm1d(channels), nn.ReLU())
        self.blocks = nn.Sequential(*[ResBlock(channels, k, dropout) for _ in range(blocks)])
        self.head = nn.Sequential(nn.Linear(channels + n_tab, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1))

    def forward(self, x, seq):
        h = self.blocks(self.stem(seq.transpose(1, 2)))       # [B, C, T]; 'same' padding (past-only window, so no leakage)
        return self.head(torch.cat([h.mean(-1), x], 1)).squeeze(-1)


class TransformerNet(nn.Module):
    def __init__(self, n_ch, n_tab, seq_len, d_model, heads, layers, ff, dropout, pos):
        super().__init__()
        self.emb = nn.Linear(n_ch, d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        if pos == "learned":
            self.pos = nn.Parameter(torch.randn(1, seq_len + 1, d_model) * 0.02)
        else:
            pe = torch.zeros(seq_len + 1, d_model)
            p = torch.arange(seq_len + 1).unsqueeze(1).float()
            div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
            pe[:, 0::2] = torch.sin(p * div)
            pe[:, 1::2] = torch.cos(p * div)[:, : pe[:, 1::2].shape[1]]
            self.register_buffer("pos", pe.unsqueeze(0))
        layer = nn.TransformerEncoderLayer(d_model, heads, ff, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.head = nn.Sequential(nn.LayerNorm(d_model + n_tab), nn.Linear(d_model + n_tab, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1))

    def forward(self, x, seq):
        mask_ch = seq[:, :, -1]
        h = self.emb(seq)
        h = torch.cat([self.cls.expand(len(h), -1, -1), h], 1) + self.pos[:, : h.shape[1] + 1]
        pad = torch.cat([torch.zeros(len(h), 1, dtype=torch.bool, device=h.device), mask_ch < 0.5], 1)
        pad[:, 1:] &= ~pad[:, 1:].all(1, keepdim=True)  # never mask everything
        h = self.enc(h, src_key_padding_mask=pad)
        return self.head(torch.cat([h[:, 0], x], 1)).squeeze(-1)


class TorchAdapter(Adapter):
    calibrated = True    # unweighted BCE -> calibrated; class_weight="balanced" (per-row weights) sets calibrated=False
    resumable = True

    def __init__(self, kind, params, seed, device):
        super().__init__(params, seed, device)
        self.name = kind
        self.kind = kind
        self.uses_sequences = kind != "mlp"
        self.seq: SeqContext | None = None
        self.ckpt_dir: Path | None = None
        self.resume = False
        self.weighted = params.get("class_weight", "none") == "balanced"
        self.calibrated = not self.weighted

    # --- sequence binding
    def bind_sequences(self, grid_t, values, mask, lookback_s, resolution_s, fit_end_ms):
        stride = self.params["seq_stride"]
        seq_len = max(int(lookback_s // (resolution_s * stride)), 2)
        self.seq = SeqContext(grid_t, values, mask, seq_len, stride, fit_end_ms)
        return seq_len

    def _build(self, n_tab):
        p = self.params
        n_ch = len(SEQ_CHANNELS) + 1
        if self.kind == "mlp":
            return MLP(n_tab, [int(h) for h in p["hidden"].split(",") if h.strip()], p["activation"], p["dropout"])
        if self.kind in ("lstm", "gru"):
            return RNNNet(self.kind, n_ch, n_tab, p["hidden_size"], p["num_layers"], p["dropout"])
        if self.kind == "resnet":
            return ResNet1D(n_ch, n_tab, p["channels"], p["blocks"], p["kernel_size"], p["dropout"])
        return TransformerNet(n_ch, n_tab, self.seq.seq_len, p["d_model"], p["heads"], p["layers"], p["ff"], p["dropout"], p["pos_encoding"])

    def _batches(self, Xt, end_idx, idx, bs):
        dev = self.device
        for i in range(0, len(idx), bs):
            b = idx[i:i + bs]
            xb = torch.from_numpy(Xt[b]).to(dev, non_blocking=True)
            sb = torch.from_numpy(self.seq.windows(end_idx[b])).to(dev, non_blocking=True) if self.uses_sequences else None
            yield b, xb, sb

    def fit(self, X, y, Xv, yv, log=print, should_cancel=lambda: False, t=None, tv=None):
        p = self.params
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.pre = Preprocessor().fit(X)
        Xt, Xvt = self.pre.transform(X), self.pre.transform(Xv)
        e_tr = self.seq.end_index(t) if self.uses_sequences else None
        e_va = self.seq.end_index(tv) if self.uses_sequences else None
        self.net = self._build(Xt.shape[1]).to(self.device)
        opt_name = p.get("optimizer", "adamw")
        if opt_name == "sgd":
            opt = torch.optim.SGD(self.net.parameters(), lr=p["lr"], momentum=0.9, weight_decay=p["weight_decay"])
        elif opt_name == "adam":
            opt = torch.optim.Adam(self.net.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
        else:
            opt = torch.optim.AdamW(self.net.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
        lossf = nn.BCEWithLogitsLoss(reduction="none")
        if self.weighted:   # same scheme as LightGBM: each class carries half the total weight (TRAINING prevalence only)
            pos = float(np.clip(y.mean(), 1e-9, 1 - 1e-9))
            w_pos, w_neg = 0.5 / pos, 0.5 / (1 - pos)
            log(f"[{self.kind}] class_weight=balanced: train prevalence={pos:.4%} w_pos={w_pos:.3f} w_neg={w_neg:.3f}; early stopping on val AUC-PR")
        else:
            w_pos = w_neg = 1.0
        start_ep, best, best_state, bad = 0, np.inf, None, 0
        ck = self.ckpt_dir / "checkpoint.pt" if self.ckpt_dir else None
        if self.resume and ck and ck.exists():
            st = torch.load(ck, map_location=self.device, weights_only=False)   # file written by this app only
            self.net.load_state_dict(st["net"])
            opt.load_state_dict(st["opt"])
            start_ep, best, bad, self.history = st["epoch"], st["best"], st["bad"], st["history"]
            best_state = st["best_state"]
            log(f"[{self.kind}] resumed from checkpoint after epoch {start_ep}")
        n_par = sum(q.numel() for q in self.net.parameters())
        log(f"[{self.kind}] device={self.device} params={n_par:,} train_rows={len(y):,} val_rows={len(yv):,}"
            + (f" seq_len={self.seq.seq_len} stride={self.seq.stride}" if self.uses_sequences else ""))
        every = p.get("train_sample_every", 1)
        rng = np.random.default_rng(self.seed)
        yt = torch.from_numpy(y.astype(np.float32))
        for ep in range(start_ep, p["epochs"]):
            t0 = time.time()
            self.net.train()
            idx = np.arange(0, len(y), every)
            idx = idx[rng.permutation(len(idx))]
            tot, n = 0.0, 0
            for k, (b, xb, sb) in enumerate(self._batches(Xt, e_tr, idx, p["batch_size"])):
                opt.zero_grad()
                yb = yt[b].to(self.device)
                loss = (lossf(self.net(xb, sb), yb) * (yb * (w_pos - w_neg) + w_neg)).mean()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
                tot += float(loss) * len(b)
                n += len(b)
                if k % 50 == 0 and should_cancel():
                    raise KeyboardInterrupt("cancelled")
            pv = self._predict(Xvt, e_va)
            eps = 1e-7
            vl = float(-np.mean(yv * np.log(np.clip(pv, eps, 1)) + (1 - yv) * np.log(np.clip(1 - pv, eps, 1))))
            row = {"epoch": ep + 1, "train_logloss": tot / max(n, 1), "val_logloss": vl, "seconds": round(time.time() - t0, 1)}
            try:
                from sklearn.metrics import average_precision_score, roc_auc_score
                if 0 < yv.sum() < len(yv):
                    row["val_auc"] = float(roc_auc_score(yv, pv))
                    row["val_aucpr"] = float(average_precision_score(yv, pv))
            except Exception:
                pass
            if self.device == "cuda":
                row["gpu_mem_mb"] = round(torch.cuda.max_memory_allocated() / 2**20)
            self.history.append(row)
            log(f"[{self.kind}] epoch {ep + 1}/{p['epochs']}: " + " ".join(f"{k}={v:.5f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items() if k != "epoch"))
            # weighted outputs are not probabilities -> unweighted val log loss would penalise the prior shift; use -AUC-PR instead
            crit = -row.get("val_aucpr", -np.inf) if self.weighted else vl
            if crit < best - 1e-6:
                best, bad = crit, 0
                best_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
            else:
                bad += 1
            if ck:
                torch.save({"net": self.net.state_dict(), "opt": opt.state_dict(), "epoch": ep + 1, "best": best, "bad": bad,
                            "history": self.history, "best_state": best_state}, ck)
            if p["patience"] and bad >= p["patience"]:
                log(f"[{self.kind}] early stopping after epoch {ep + 1} (no val {'AUC-PR' if self.weighted else 'log-loss'} improvement for {bad} epochs)")
                break
        if best_state is not None:
            self.net.load_state_dict(best_state)

    @torch.no_grad()
    def _predict(self, Xt, e_idx):
        self.net.eval()
        out = np.empty(len(Xt), np.float32)
        for b, xb, sb in self._batches(Xt, e_idx, np.arange(len(Xt)), 4096):
            out[b] = torch.sigmoid(self.net(xb, sb)).float().cpu().numpy()
        return out

    def predict_score(self, X, t=None):
        e = self.seq.end_index(t) if self.uses_sequences else None
        return self._predict(self.pre.transform(X), e)

    def diagnostics(self):
        d = {"parameters": int(sum(q.numel() for q in self.net.parameters())), "device": self.device,
             "architecture": str(self.net)[:4000]}
        if self.uses_sequences:
            d.update({"seq_len": self.seq.seq_len, "seq_stride": self.seq.stride, "channels": SEQ_CHANNELS + ["mask"]})
        return d

    def save(self, d: Path):
        d.mkdir(parents=True, exist_ok=True)
        torch.save(self.net.state_dict(), d / "model.pt")
        (d / "pre.json").write_text(json.dumps(self.pre.state()))

    def load(self, d: Path):
        raise NotImplementedError("Reloading torch models needs the bound sequence context; use the run's saved predictions")
