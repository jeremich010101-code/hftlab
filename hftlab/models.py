"""Model registry and a common adapter interface.

Adapter contract:
  fit(X_train, y_train, X_val, y_val, log, should_cancel) -> None
  predict_score(X) -> np.ndarray in [0, 1] (probability-like SCORE; calibrated only if `calibrated`)
  save(dir) / load(dir)  (safe formats only: JSON, native booster files, skops-free joblib is NOT
                          used; sklearn models are saved with pickle ONLY inside the run directory
                          the application created, and are never loaded from user-supplied paths)
  history: list of per-epoch/iteration dicts; diagnostics(): dict; feature_importance(): dict | None

Learned preprocessing (median imputer + standard scaler) is fitted on the training partition only.
Sequence models receive past-only windows (see `SequenceBuilder`).

Architectures:
  mlp        : Linear-act-Dropout blocks -> Linear(1)
  lstm / gru : stacked recurrent layers on [seq_len, channels], last hidden state + tabular features -> MLP head
  resnet     : temporal 1-D residual network: stem Conv1d -> N residual blocks (Conv1d-BN-ReLU-Conv1d-BN + skip)
               -> global average pool over time, concatenated with tabular features -> Linear head
  attention  : temporal Transformer encoder (linear embedding + sinusoidal or learned positional encoding,
               TransformerEncoder layers with a learned [CLS] token, pre-LN) -> CLS + tabular -> Linear head
"""
from __future__ import annotations

import json
import math
import pickle
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from . import config as C

# ----------------------------------------------------------------- hyperparameter schemas
# (name, type, default, min, max or choices, tooltip)
P = dict
HPARAMS: dict[str, list[dict]] = {
    "dummy": [],
    "logreg": [P(name="C", type="float", default=0.1, min=1e-4, max=100, tip="Inverse L2 regularisation strength"),
               P(name="class_weight", type="choice", default="balanced", choices=["balanced", "none"], tip="Class weighting from training-set prevalence")],
    "xgboost": [
        P(name="n_estimators", type="int", default=600, min=10, max=5000, tip="Maximum boosting rounds (early stopping on validation)"),
        P(name="learning_rate", type="float", default=0.05, min=0.001, max=0.5, tip="Shrinkage per round"),
        P(name="max_depth", type="int", default=5, min=1, max=12, tip="Tree depth"),
        P(name="subsample", type="float", default=0.8, min=0.3, max=1.0, tip="Row subsampling per tree"),
        P(name="colsample_bytree", type="float", default=0.7, min=0.1, max=1.0, tip="Feature subsampling per tree"),
        P(name="reg_lambda", type="float", default=1.0, min=0, max=100, tip="L2 regularisation"),
        P(name="min_child_weight", type="float", default=5.0, min=0, max=1000, tip="Minimum hessian per leaf"),
        P(name="early_stopping_rounds", type="int", default=50, min=0, max=1000, tip="Stop after N rounds without validation improvement (0 = off)"),
        P(name="scale_pos_weight", type="choice", default="auto", choices=["auto", "none"], tip="auto = negatives/positives from TRAINING data")],
    "lightgbm": [
        P(name="n_estimators", type="int", default=600, min=10, max=5000, tip="Maximum boosting rounds (early stopping on validation)"),
        P(name="learning_rate", type="float", default=0.05, min=0.001, max=0.5, tip="Shrinkage per round"),
        P(name="num_leaves", type="int", default=31, min=2, max=1024, tip="Leaves per tree"),
        P(name="max_depth", type="int", default=-1, min=-1, max=16, tip="-1 = unlimited"),
        P(name="subsample", type="float", default=0.8, min=0.3, max=1.0, tip="Row bagging fraction"),
        P(name="colsample_bytree", type="float", default=0.7, min=0.1, max=1.0, tip="Feature fraction"),
        P(name="reg_lambda", type="float", default=1.0, min=0, max=100, tip="L2 regularisation"),
        P(name="min_child_samples", type="int", default=200, min=1, max=100000, tip="Minimum samples per leaf"),
        P(name="early_stopping_rounds", type="int", default=50, min=0, max=1000, tip="0 = off"),
        P(name="class_weight", type="choice", default="none", choices=["none", "balanced"], tip="Training-set class weighting")],
    "random_forest": [
        P(name="n_estimators", type="int", default=300, min=10, max=3000, tip="Number of trees"),
        P(name="max_depth", type="int", default=12, min=1, max=64, tip="Maximum depth"),
        P(name="min_samples_leaf", type="int", default=50, min=1, max=100000, tip="Minimum samples per leaf"),
        P(name="max_features", type="choice", default="sqrt", choices=["sqrt", "log2", "0.3", "0.5", "1.0"], tip="Features considered per split"),
        P(name="class_weight", type="choice", default="balanced_subsample", choices=["none", "balanced", "balanced_subsample"], tip="Training-set class weighting")],
    "svc": [
        P(name="kernel", type="choice", default="rbf", choices=["rbf", "linear", "poly", "sigmoid"], tip="Kernel; RBF is O(n^2)-O(n^3) in rows"),
        P(name="C", type="float", default=1.0, min=1e-4, max=1000, tip="Regularisation"),
        P(name="gamma", type="choice", default="scale", choices=["scale", "auto"], tip="Kernel coefficient"),
        P(name="class_weight", type="choice", default="balanced", choices=["none", "balanced"], tip="Training-set class weighting"),
        P(name="max_rows", type="int", default=20000, min=1000, max=200000, tip="Training rows used (chronologically spread, stratified). Kernel SVC is not run on millions of rows")],
    "mlp": [
        P(name="hidden", type="str", default="128,64", tip="Comma-separated hidden layer sizes"),
        P(name="activation", type="choice", default="relu", choices=["relu", "gelu", "tanh"], tip="Activation"),
        P(name="dropout", type="float", default=0.2, min=0, max=0.9, tip="Dropout"),
        P(name="optimizer", type="choice", default="adamw", choices=["adamw", "adam", "sgd"], tip="Optimizer"),
        P(name="lr", type="float", default=1e-3, min=1e-6, max=1, tip="Learning rate"),
        P(name="weight_decay", type="float", default=1e-4, min=0, max=1, tip="Weight decay"),
        P(name="batch_size", type="int", default=1024, min=16, max=65536, tip="Batch size"),
        P(name="epochs", type="int", default=20, min=1, max=500, tip="Maximum epochs"),
        P(name="patience", type="int", default=4, min=0, max=100, tip="Early stopping patience on validation log loss (0 = off)"),
        P(name="class_weight", type="choice", default="none", choices=["none", "balanced"], tip="Training-set class weighting via per-row BCE weights (balanced = each class contributes half the loss; outputs are then NOT calibrated probabilities and early stopping uses validation AUC-PR)")],
}
_SEQ_COMMON = [
    P(name="seq_stride", type="int", default=1, min=1, max=60, tip="Take every k-th base-grid step inside the look-back (coarser = shorter sequences)"),
    P(name="dropout", type="float", default=0.2, min=0, max=0.9, tip="Dropout"),
    P(name="lr", type="float", default=1e-3, min=1e-6, max=1, tip="Learning rate (AdamW)"),
    P(name="weight_decay", type="float", default=1e-4, min=0, max=1, tip="Weight decay"),
    P(name="batch_size", type="int", default=512, min=16, max=16384, tip="Batch size"),
    P(name="epochs", type="int", default=10, min=1, max=300, tip="Maximum epochs"),
    P(name="patience", type="int", default=3, min=0, max=100, tip="Early stopping patience (0 = off)"),
    P(name="train_sample_every", type="int", default=1, min=1, max=100, tip="Use every k-th training decision (sequence sampling) to cut runtime"),
    P(name="class_weight", type="choice", default="none", choices=["none", "balanced"], tip="Training-set class weighting via per-row BCE weights (balanced = each class contributes half the loss; outputs are then NOT calibrated probabilities and early stopping uses validation AUC-PR)")]
HPARAMS["lstm"] = [P(name="hidden_size", type="int", default=64, min=4, max=1024, tip="Hidden units"),
                   P(name="num_layers", type="int", default=2, min=1, max=6, tip="Stacked layers")] + _SEQ_COMMON
HPARAMS["gru"] = [P(name="hidden_size", type="int", default=64, min=4, max=1024, tip="Hidden units"),
                  P(name="num_layers", type="int", default=2, min=1, max=6, tip="Stacked layers")] + _SEQ_COMMON
HPARAMS["resnet"] = [P(name="blocks", type="int", default=3, min=1, max=12, tip="Residual blocks"),
                     P(name="channels", type="int", default=64, min=8, max=512, tip="Conv channels"),
                     P(name="kernel_size", type="int", default=5, min=3, max=15, tip="Conv kernel (odd)")] + _SEQ_COMMON
HPARAMS["attention"] = [P(name="d_model", type="int", default=64, min=8, max=512, tip="Embedding size (divisible by heads)"),
                        P(name="heads", type="int", default=4, min=1, max=16, tip="Attention heads"),
                        P(name="layers", type="int", default=2, min=1, max=8, tip="Encoder layers"),
                        P(name="ff", type="int", default=128, min=16, max=4096, tip="Feed-forward size"),
                        P(name="pos_encoding", type="choice", default="sinusoidal", choices=["sinusoidal", "learned"], tip="Positional encoding")] + _SEQ_COMMON


def validate_params(model: str, params: dict) -> dict:
    """Fill defaults, coerce types, check ranges. Raises ValueError with an actionable message."""
    spec = {p["name"]: p for p in HPARAMS[model]}
    unknown = set(params) - set(spec)
    if unknown:
        raise ValueError(f"unknown {model} hyperparameter(s): {sorted(unknown)}")
    out = {}
    for n, p in spec.items():
        v = params.get(n, p["default"])
        try:
            if p["type"] == "int":
                v = int(v)
            elif p["type"] == "float":
                v = float(v)
            else:
                v = str(v)
        except (TypeError, ValueError):
            raise ValueError(f"{model}.{n}: cannot parse {v!r} as {p['type']}")
        if p["type"] in ("int", "float") and not (p["min"] <= v <= p["max"]):
            raise ValueError(f"{model}.{n}={v} outside [{p['min']}, {p['max']}]")
        if p["type"] == "choice" and v not in p["choices"]:
            raise ValueError(f"{model}.{n}={v!r} not in {p['choices']}")
        out[n] = v
    if model == "mlp":
        try:
            hs = [int(x) for x in out["hidden"].split(",") if x.strip()]
            assert hs and all(1 <= h <= 8192 for h in hs)
        except Exception:
            raise ValueError("mlp.hidden must be comma-separated positive ints, e.g. '128,64'")
    if model == "attention" and out["d_model"] % out["heads"]:
        raise ValueError("attention.d_model must be divisible by attention.heads")
    if model == "resnet" and out["kernel_size"] % 2 == 0:
        raise ValueError("resnet.kernel_size must be odd")
    return out


def resource_warnings(model: str, params: dict, n_rows: int, seq_len: int | None, device: str) -> list[str]:
    w = []
    if model == "svc":
        n = min(n_rows, params.get("max_rows", 20000))
        if params.get("kernel") != "linear" and n > 50000:
            w.append(f"Kernel SVC on {n:,} rows is likely to take hours and >10 GB RAM; consider max_rows <= 50,000")
        if n_rows > params.get("max_rows", 20000):
            w.append(f"SVC trains on a {params.get('max_rows', 20000):,}-row subsample of {n_rows:,} training rows")
    if model == "random_forest" and n_rows * params.get("n_estimators", 300) > 3e9:
        w.append("Random forest with this many rows x trees may take a long time and a lot of RAM")
    if model in C.SEQUENCE_MODELS and seq_len:
        cells = n_rows / max(params.get("train_sample_every", 1), 1) * seq_len
        if cells > 2e9:
            w.append(f"Sequence training touches ~{cells:.1e} timestep-samples per epoch; increase seq_stride or train_sample_every")
        if model == "attention" and seq_len > 512:
            w.append(f"Attention over {seq_len} steps is quadratic in memory; increase seq_stride")
        if device == "cpu":
            w.append("Sequence model on CPU: expect slow epochs")
    return w


# ----------------------------------------------------------------- preprocessing
class Preprocessor:
    """Median imputation + standardisation, fitted on TRAINING rows only."""

    def fit(self, X: np.ndarray):
        X = np.asarray(X, float)
        with np.errstate(all="ignore"):
            self.med = np.nanmedian(X, axis=0)
        self.med = np.where(np.isfinite(self.med), self.med, 0.0)
        Z = self._impute(X)
        self.mu = Z.mean(0)
        self.sd = Z.std(0)
        self.sd[self.sd < 1e-12] = 1.0
        return self

    def _impute(self, X):
        X = np.array(X, float, copy=True)
        X[~np.isfinite(X)] = np.nan
        idx = np.where(np.isnan(X))
        X[idx] = self.med[idx[1]]
        return X

    def transform(self, X):
        return np.clip((self._impute(X) - self.mu) / self.sd, -10, 10).astype(np.float32)

    def state(self):
        return {"med": self.med.tolist(), "mu": self.mu.tolist(), "sd": self.sd.tolist()}

    @classmethod
    def from_state(cls, s):
        p = cls()
        p.med, p.mu, p.sd = (np.array(s[k]) for k in ("med", "mu", "sd"))
        return p


# ----------------------------------------------------------------- base adapter
class Adapter:
    name = "base"
    calibrated = False      # True only when outputs are fitted probabilities (log-loss trained / calibrated)
    resumable = False
    uses_sequences = False

    def __init__(self, params: dict, seed: int, device: str = "cpu"):
        self.params, self.seed, self.device = params, seed, device
        self.history: list[dict] = []
        self.feature_names: list[str] = []

    def fit(self, X, y, Xv, yv, log=print, should_cancel=lambda: False):
        raise NotImplementedError

    def predict_score(self, X) -> np.ndarray:
        raise NotImplementedError

    def feature_importance(self):
        return None

    def diagnostics(self) -> dict:
        return {}

    def save(self, d: Path):
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "model.pkl", "wb") as f:
            pickle.dump(self.model, f)

    def load(self, d: Path):
        with open(d / "model.pkl", "rb") as f:   # only files written by this application
            self.model = pickle.load(f)


class DummyAdapter(Adapter):
    name = "dummy"
    calibrated = True

    def fit(self, X, y, Xv, yv, log=print, should_cancel=lambda: False):
        self.p = float(np.mean(y))
        log(f"[dummy] constant training prevalence p={self.p:.5f}")

    def predict_score(self, X):
        return np.full(len(X), self.p)

    def save(self, d):
        d.mkdir(parents=True, exist_ok=True)
        (d / "model.json").write_text(json.dumps({"p": self.p}))

    def load(self, d):
        self.p = json.loads((d / "model.json").read_text())["p"]


class LogRegAdapter(Adapter):
    name = "logreg"

    def fit(self, X, y, Xv, yv, log=print, should_cancel=lambda: False):
        from sklearn.linear_model import LogisticRegression
        self.pre = Preprocessor().fit(X)
        cw = None if self.params["class_weight"] == "none" else "balanced"
        self.calibrated = cw is None
        self.model = LogisticRegression(C=self.params["C"], class_weight=cw, max_iter=2000, random_state=self.seed)
        self.model.fit(self.pre.transform(X), y)
        log(f"[logreg] fitted on {len(y):,} rows; class_weight={cw}")

    def predict_score(self, X):
        return self.model.predict_proba(self.pre.transform(X))[:, 1]

    def feature_importance(self):
        return dict(zip(self.feature_names, np.abs(self.model.coef_[0]).tolist()))

    def diagnostics(self):
        return {"coefficients": dict(zip(self.feature_names, self.model.coef_[0].round(5).tolist()))}

    def save(self, d):
        super().save(d)
        (d / "pre.json").write_text(json.dumps(self.pre.state()))

    def load(self, d):
        super().load(d)
        self.pre = Preprocessor.from_state(json.loads((d / "pre.json").read_text()))


class XGBAdapter(Adapter):
    name = "xgboost"
    calibrated = True

    def fit(self, X, y, Xv, yv, log=print, should_cancel=lambda: False):
        import xgboost as xgb
        p = self.params
        spw = (len(y) - y.sum()) / max(y.sum(), 1) if p["scale_pos_weight"] == "auto" else 1.0
        self.calibrated = p["scale_pos_weight"] == "none"
        dtr = xgb.DMatrix(np.asarray(X, np.float32), label=y)
        dva = xgb.DMatrix(np.asarray(Xv, np.float32), label=yv)
        prm = {"objective": "binary:logistic", "eval_metric": ["logloss", "aucpr"], "eta": p["learning_rate"],
               "max_depth": p["max_depth"], "subsample": p["subsample"], "colsample_bytree": p["colsample_bytree"],
               "lambda": p["reg_lambda"], "min_child_weight": p["min_child_weight"], "scale_pos_weight": spw,
               "seed": self.seed, "tree_method": "hist", "device": "cuda" if self.device == "cuda" else "cpu"}
        hist = self.history

        class CB(xgb.callback.TrainingCallback):
            def after_iteration(self, model, epoch, evals_log):
                row = {"iter": epoch + 1}
                for ds, m in evals_log.items():
                    for k, v in m.items():
                        row[f"{ds}_{k}"] = float(v[-1])
                hist.append(row)
                if (epoch + 1) % 25 == 0 or epoch == 0:
                    log(f"[xgboost] iter {epoch + 1}: " + " ".join(f"{k}={v:.5f}" for k, v in row.items() if k != "iter"))
                return bool(should_cancel())

        es = p["early_stopping_rounds"] or None
        self.model = xgb.train(prm, dtr, p["n_estimators"], evals=[(dtr, "train"), (dva, "val")],
                               early_stopping_rounds=es, callbacks=[CB()], verbose_eval=False)
        self.best_iter = int(getattr(self.model, "best_iteration", len(hist) - 1))
        if es and len(hist) < p["n_estimators"]:
            log(f"[xgboost] early stopping at iteration {len(hist)}; best iteration {self.best_iter + 1}")

    def predict_score(self, X):
        import xgboost as xgb
        return self.model.predict(xgb.DMatrix(np.asarray(X, np.float32)), iteration_range=(0, self.best_iter + 1))

    def feature_importance(self):
        g = self.model.get_score(importance_type="gain")
        return {self.feature_names[int(k[1:])] if k.startswith("f") and k[1:].isdigit() else k: v for k, v in g.items()}

    def diagnostics(self):
        return {"best_iteration": self.best_iter + 1}

    def save(self, d):
        d.mkdir(parents=True, exist_ok=True)
        self.model.save_model(d / "model.ubj")
        (d / "meta.json").write_text(json.dumps({"best_iter": self.best_iter}))

    def load(self, d):
        import xgboost as xgb
        self.model = xgb.Booster()
        self.model.load_model(d / "model.ubj")
        self.best_iter = json.loads((d / "meta.json").read_text())["best_iter"]


class LGBAdapter(Adapter):
    name = "lightgbm"
    calibrated = True

    def fit(self, X, y, Xv, yv, log=print, should_cancel=lambda: False):
        import lightgbm as lgb
        p = self.params
        self.calibrated = p["class_weight"] == "none"
        w = None
        if p["class_weight"] == "balanced":
            pos = max(y.mean(), 1e-9)
            w = np.where(y == 1, 0.5 / pos, 0.5 / (1 - pos))
        dtr = lgb.Dataset(np.asarray(X, np.float32), y, weight=w, free_raw_data=False)
        dva = lgb.Dataset(np.asarray(Xv, np.float32), yv, reference=dtr)
        prm = {"objective": "binary", "metric": ["binary_logloss", "average_precision"], "learning_rate": p["learning_rate"],
               "num_leaves": p["num_leaves"], "max_depth": p["max_depth"], "bagging_fraction": p["subsample"], "bagging_freq": 1,
               "feature_fraction": p["colsample_bytree"], "lambda_l2": p["reg_lambda"], "min_data_in_leaf": p["min_child_samples"],
               "seed": self.seed, "deterministic": True, "num_threads": 0, "verbose": -1}
        hist = self.history

        def cb(env):
            row = {"iter": env.iteration + 1}
            for ds, m, v, _ in env.evaluation_result_list:
                row[f"{ds}_{m}"] = float(v)
            hist.append(row)
            if (env.iteration + 1) % 25 == 0 or env.iteration == 0:
                log(f"[lightgbm] iter {env.iteration + 1}: " + " ".join(f"{k}={v:.5f}" for k, v in row.items() if k != "iter"))
            if should_cancel():
                raise KeyboardInterrupt("cancelled")

        cbs = [cb]
        if p["early_stopping_rounds"]:
            cbs.append(lgb.early_stopping(p["early_stopping_rounds"], first_metric_only=True, verbose=False))
        self.model = lgb.train(prm, dtr, p["n_estimators"], valid_sets=[dtr, dva], valid_names=["train", "val"], callbacks=cbs)
        self.best_iter = self.model.best_iteration or len(hist)
        if p["early_stopping_rounds"] and len(hist) < p["n_estimators"]:
            log(f"[lightgbm] early stopping at iteration {len(hist)}; best iteration {self.best_iter}")

    def predict_score(self, X):
        return self.model.predict(np.asarray(X, np.float32), num_iteration=self.best_iter)

    def feature_importance(self):
        return dict(zip(self.feature_names, self.model.feature_importance("gain").tolist()))

    def diagnostics(self):
        return {"best_iteration": self.best_iter}

    def save(self, d):
        d.mkdir(parents=True, exist_ok=True)
        self.model.save_model(str(d / "model.txt"))
        (d / "meta.json").write_text(json.dumps({"best_iter": self.best_iter}))

    def load(self, d):
        import lightgbm as lgb
        self.model = lgb.Booster(model_file=str(d / "model.txt"))
        self.best_iter = json.loads((d / "meta.json").read_text())["best_iter"]


class RFAdapter(Adapter):
    name = "random_forest"

    def fit(self, X, y, Xv, yv, log=print, should_cancel=lambda: False):
        from sklearn.ensemble import RandomForestClassifier
        p = self.params
        mf = p["max_features"]
        mf = float(mf) if mf[0].isdigit() else mf
        cw = None
        if p["class_weight"] != "none":   # explicit weights from TRAINING prevalence (warm_start-safe)
            pos = max(float(np.mean(y)), 1e-9)
            cw = {0: 0.5 / (1 - pos), 1: 0.5 / pos}
        self.calibrated = False
        self.pre = Preprocessor().fit(X)
        self.model = RandomForestClassifier(n_estimators=p["n_estimators"], max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"],
                                            max_features=mf, class_weight=cw, n_jobs=-1, random_state=self.seed, warm_start=True)
        Xt = self.pre.transform(X)
        step = max(p["n_estimators"] // 10, 1)
        n = 0
        while n < p["n_estimators"]:
            if should_cancel():
                raise KeyboardInterrupt("cancelled")
            n = min(n + step, p["n_estimators"])
            self.model.set_params(n_estimators=n)
            self.model.fit(Xt, y)
            log(f"[random_forest] {n}/{p['n_estimators']} trees")
            self.history.append({"iter": n})

    def predict_score(self, X):
        return self.model.predict_proba(self.pre.transform(X))[:, 1]

    def feature_importance(self):
        return dict(zip(self.feature_names, self.model.feature_importances_.tolist()))

    def save(self, d):
        super().save(d)
        (d / "pre.json").write_text(json.dumps(self.pre.state()))

    def load(self, d):
        super().load(d)
        self.pre = Preprocessor.from_state(json.loads((d / "pre.json").read_text()))


class SVCAdapter(Adapter):
    """Kernel SVC trained on a bounded, chronologically spread, stratified subsample.
    Output is a decision-function SCORE squashed by a sigmoid; it is NOT a probability unless the
    experiment applies Platt/isotonic calibration on the validation set (default for SVC)."""
    name = "svc"
    calibrated = False

    def fit(self, X, y, Xv, yv, log=print, should_cancel=lambda: False):
        from sklearn.svm import SVC
        p = self.params
        rng = np.random.default_rng(self.seed)
        idx = np.arange(len(y))
        if len(y) > p["max_rows"]:
            pos, neg = idx[y == 1], idx[y == 0]
            k_pos = min(len(pos), max(int(p["max_rows"] * max(y.mean(), 0.1)), 1))
            sel = np.r_[rng.choice(pos, k_pos, replace=False), rng.choice(neg, p["max_rows"] - k_pos, replace=False)]
            idx = np.sort(sel)
            log(f"[svc] WARNING: training on {len(idx):,} of {len(y):,} rows (max_rows); positives oversampled to {k_pos:,}")
        self.pre = Preprocessor().fit(X)  # imputer/scaler still fitted on the full training partition
        cw = None if p["class_weight"] == "none" else "balanced"
        self.model = SVC(kernel=p["kernel"], C=p["C"], gamma=p["gamma"], class_weight=cw, probability=False, random_state=self.seed,
                         cache_size=1000)
        t0 = time.time()
        self.model.fit(self.pre.transform(np.asarray(X)[idx]), y[idx])
        self.n_train_used = int(len(idx))
        log(f"[svc] fitted kernel={p['kernel']} on {len(idx):,} rows in {time.time() - t0:.1f}s; "
            f"{int(self.model.n_support_.sum()):,} support vectors")

    def predict_score(self, X):
        Z = self.pre.transform(X)
        out = np.empty(len(Z))
        for i in range(0, len(Z), 20000):
            out[i:i + 20000] = self.model.decision_function(Z[i:i + 20000])
        return 1 / (1 + np.exp(-out))

    def diagnostics(self):
        return {"support_vectors": int(self.model.n_support_.sum()), "train_rows_used": self.n_train_used,
                "output": "sigmoid(decision_function) score, not a probability"}

    def save(self, d):
        super().save(d)
        (d / "pre.json").write_text(json.dumps(self.pre.state()))

    def load(self, d):
        super().load(d)
        self.pre = Preprocessor.from_state(json.loads((d / "pre.json").read_text()))


ADAPTERS: dict[str, type[Adapter]] = {"dummy": DummyAdapter, "logreg": LogRegAdapter, "xgboost": XGBAdapter,
                                      "lightgbm": LGBAdapter, "random_forest": RFAdapter, "svc": SVCAdapter}


def resolve_device(req: str) -> str:
    try:
        import torch
        has = torch.cuda.is_available()
    except Exception:
        has = False
    if req == "cuda" and not has:
        raise ValueError("CUDA requested but not available")
    return "cuda" if (req in ("auto", "cuda") and has) else "cpu"


def make_adapter(model: str, params: dict, seed: int, device: str) -> Adapter:
    if model in C.TORCH_MODELS:
        from .nets import TorchAdapter
        return TorchAdapter(model, params, seed, device)
    return ADAPTERS[model](params, seed, device)


def load_adapter(model: str, params: dict, d: Path, feature_names, device="cpu") -> Adapter:
    a = make_adapter(model, params, 0, device)
    a.feature_names = list(feature_names)
    a.load(d)
    return a
