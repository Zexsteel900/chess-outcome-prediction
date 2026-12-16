"""PyTorch MLP (18 features) and CNN (12x8x8 board + 3 ratings) with CV and early stopping.

Protocol (same as the sklearn models):
1. Tune at move 20 with 5-fold stratified CV on the training set, scored on macro-F1.
   Inside every CV fold, 10% of the training folds (stratified) is held out for early
   stopping on the class-weighted validation loss; the CV validation fold is only scored.
   The scaler is fit on the remaining 90% only. Results are saved in the same format as
   sklearn's cv_results_ (results/cv/<model>_cv_results.csv, <model>_best_params.json).
2. Final: for each checkpoint, train with the best hyper-parameters on the training set
   (again 90% fit / 10% early stopping), evaluate once on the test set.

Loss: CrossEntropyLoss with balanced class weights n / (3 * n_k). Optimiser: Adam.

Usage:  python src/train_torch.py --model mlp|cnn|all [--stage tune|final|all]
"""
import argparse
import copy
import itertools
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from common import (CHECKPOINTS, CV_DIR, FEATURE_COLS, MODEL_DIR, RATING_COLS, SEED,
                    TUNE_CHECKPOINT, compute_metrics, ensure_dirs, load_checkpoint,
                    print_metrics, save_metrics, save_predictions, set_seed)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 512
MAX_EPOCHS = 40
PATIENCE = 5
DENSE_UNITS = 128            # CNN dense layer width (fixed)
ES_FRACTION = 0.10           # share of the training portion held out for early stopping

GRIDS = {
    "mlp": {"width": [64, 128], "dropout": [0.1, 0.3], "lr": [1e-3, 3e-4], "weight_decay": [0, 1e-4]},
    "cnn": {"channels": [32, 64], "dropout": [0.1, 0.3], "lr": [1e-3, 3e-4], "weight_decay": [0, 1e-4]},
}


# ---------------------------------------------------------------- models
class MLP(nn.Module):
    """Two hidden layers with ReLU and dropout, 3 output logits."""

    def __init__(self, n_in, width, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, width), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(width, width), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(width, 3))

    def forward(self, x):
        return self.net(x)


class BoardCNN(nn.Module):
    """Two 3x3 conv layers (padding 1) + ReLU, flatten, concat 3 ratings, dense + dropout, 3 logits."""

    def __init__(self, channels, dropout, n_extra=3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(12, channels, 3, padding=1), nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(),
            nn.Flatten())
        self.head = nn.Sequential(
            nn.Linear(channels * 64 + n_extra, DENSE_UNITS), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(DENSE_UNITS, 3))

    def forward(self, boards, ratings):
        z = self.conv(boards.float())                 # uint8 -> float32 per batch
        return self.head(torch.cat([z, ratings], dim=1))


def build_model(kind, params):
    if kind == "mlp":
        return MLP(len(FEATURE_COLS), params["width"], params["dropout"])
    return BoardCNN(params["channels"], params["dropout"])


# ---------------------------------------------------------------- data
class Standardizer:
    """Mean/std scaler fit on training rows only."""

    def fit(self, X):
        self.mean, self.std = X.mean(0), X.std(0)
        self.std[self.std == 0] = 1.0
        return self

    def transform(self, X):
        return ((X - self.mean) / self.std).astype(np.float32)


def load_arrays(kind, n, split):
    """Return (inputs dict of numpy arrays, y, ids) for a model kind at checkpoint n."""
    d = load_checkpoint(n, split, with_boards=(kind == "cnn"))
    if kind == "mlp":
        inputs = {"x": d["X"][FEATURE_COLS].to_numpy(np.float64)}
    else:
        inputs = {"boards": d["boards"], "ratings": d["X"][RATING_COLS].to_numpy(np.float64)}
    return inputs, d["y"], d["ids"]


def to_tensors(kind, inputs, idx, scaler):
    """Select rows idx, standardize the numeric part with scaler, move to DEVICE."""
    if kind == "mlp":
        return (torch.from_numpy(scaler.transform(inputs["x"][idx])).to(DEVICE),)
    return (torch.from_numpy(inputs["boards"][idx]).to(DEVICE),
            torch.from_numpy(scaler.transform(inputs["ratings"][idx])).to(DEVICE))


def numeric_part(kind, inputs):
    return inputs["x"] if kind == "mlp" else inputs["ratings"]


def class_weights(y):
    counts = np.bincount(y, minlength=3).astype(np.float64)
    return torch.tensor(len(y) / (3 * counts), dtype=torch.float32, device=DEVICE)


# ---------------------------------------------------------------- training
@torch.no_grad()
def predict_proba(model, tensors, batch=8192):
    model.eval()
    n = tensors[0].shape[0]
    out = [torch.softmax(model(*(t[i:i + batch] for t in tensors)), 1) for i in range(0, n, batch)]
    return torch.cat(out).cpu().numpy()


@torch.no_grad()
def weighted_loss(model, tensors, y, loss_fn, batch=8192):
    model.eval()
    n, total = y.shape[0], 0.0
    for i in range(0, n, batch):
        logits = model(*(t[i:i + batch] for t in tensors))
        total += loss_fn(logits, y[i:i + batch]).item() * min(batch, n - i)
    return total / n


def train_model(kind, params, inputs, y, fit_idx, es_idx, seed=SEED):
    """Train on rows fit_idx with early stopping on rows es_idx.

    Returns (best model, fitted scaler, epochs trained, best epoch).
    """
    set_seed(seed)
    scaler = Standardizer().fit(numeric_part(kind, inputs)[fit_idx])
    Xf, Xe = to_tensors(kind, inputs, fit_idx, scaler), to_tensors(kind, inputs, es_idx, scaler)
    yf = torch.from_numpy(y[fit_idx]).to(DEVICE)
    ye = torch.from_numpy(y[es_idx]).to(DEVICE)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(y[fit_idx]))

    model = build_model(kind, params).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    best_loss, best_state, best_epoch, epoch = float("inf"), None, 0, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        perm = torch.randperm(len(yf), device=DEVICE, generator=gen)
        for i in range(0, len(perm), BATCH_SIZE):
            b = perm[i:i + BATCH_SIZE]
            opt.zero_grad(set_to_none=True)
            loss_fn(model(*(t[b] for t in Xf)), yf[b]).backward()
            opt.step()
        val = weighted_loss(model, Xe, ye, loss_fn)
        if val < best_loss - 1e-4:
            best_loss, best_state, best_epoch = val, copy.deepcopy(model.state_dict()), epoch
        elif epoch - best_epoch >= PATIENCE:
            break
    model.load_state_dict(best_state)
    return model, scaler, epoch, best_epoch


def es_split(idx, y, seed=SEED):
    """Split training rows idx into (fit rows, early-stopping rows), stratified."""
    fit, es = train_test_split(idx, test_size=ES_FRACTION, stratify=y[idx], random_state=seed)
    return np.sort(fit), np.sort(es)


# ---------------------------------------------------------------- CV tuning
def param_grid(kind):
    keys = list(GRIDS[kind])
    return [dict(zip(keys, vals)) for vals in itertools.product(*GRIDS[kind].values())]


def tune(kind):
    """5-fold stratified CV over the grid at the tuning checkpoint (macro-F1)."""
    inputs, y, _ = load_arrays(kind, TUNE_CHECKPOINT, "train")
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y))
    rows = []
    for c, params in enumerate(param_grid(kind), 1):
        scores, epochs, t0 = [], [], time.time()
        for k, (tr_idx, va_idx) in enumerate(folds):
            fit_idx, es_idx = es_split(tr_idx, y)
            model, scaler, _, best_ep = train_model(kind, params, inputs, y, fit_idx, es_idx)
            proba = predict_proba(model, to_tensors(kind, inputs, va_idx, scaler))
            scores.append(f1_score(y[va_idx], proba.argmax(1), average="macro"))
            epochs.append(best_ep)
        row = {f"param_{p}": v for p, v in params.items()}
        row.update({f"split{k}_test_score": s for k, s in enumerate(scores)})
        row.update(mean_test_score=np.mean(scores), std_test_score=np.std(scores),
                   mean_best_epoch=np.mean(epochs), mean_fit_time=(time.time() - t0) / 5)
        rows.append(row)
        print(f"[{kind}] {c:2d}/{len(param_grid(kind))} {params} -> CV macro-F1 "
              f"{row['mean_test_score']:.4f} +/- {row['std_test_score']:.4f} "
              f"(best epoch ~{row['mean_best_epoch']:.0f}, {time.time() - t0:.0f} s)", flush=True)
    res = pd.DataFrame(rows)
    res["rank_test_score"] = res["mean_test_score"].rank(ascending=False, method="min").astype(int)
    res.to_csv(CV_DIR / f"{kind}_cv_results.csv", index=False)
    best_row = res.loc[res["mean_test_score"].idxmax()]
    best = {p: _py(best_row[f"param_{p}"]) for p in GRIDS[kind]}
    info = {"model": kind, "best_params": best, "best_cv_macro_f1": float(best_row["mean_test_score"]),
            "n_train": int(len(y)), "tune_checkpoint": TUNE_CHECKPOINT}
    with open(CV_DIR / f"{kind}_best_params.json", "w") as f:
        json.dump(info, f, indent=2)
    print(f"[{kind}] best CV macro-F1 {info['best_cv_macro_f1']:.4f} with {best}")
    return best


def _py(v):
    """numpy scalar -> python scalar (ints stay ints)."""
    v = v.item() if hasattr(v, "item") else v
    return int(v) if isinstance(v, float) and v.is_integer() and v >= 1 else v


# ---------------------------------------------------------------- final fit
def fit_and_evaluate(kind, n, best):
    """Train on checkpoint n's training set with the tuned parameters; evaluate on test."""
    inputs, y, _ = load_arrays(kind, n, "train")
    fit_idx, es_idx = es_split(np.arange(len(y)), y)
    t0 = time.time()
    model, scaler, n_epochs, best_ep = train_model(kind, best, inputs, y, fit_idx, es_idx)
    fit_s = time.time() - t0
    t_inputs, t_y, t_ids = load_arrays(kind, n, "test")
    proba = predict_proba(model, to_tensors(kind, t_inputs, np.arange(len(t_y)), scaler))
    y_pred = proba.argmax(1)
    m = compute_metrics(t_y, y_pred, proba)
    save_predictions(kind, n, t_ids, t_y, y_pred, proba)
    save_metrics(kind, n, m, {"best_params": best, "n_train": int(len(fit_idx)),
                              "epochs_trained": n_epochs, "best_epoch": best_ep,
                              "fit_seconds": round(fit_s, 1)})
    torch.save({"state_dict": model.state_dict(), "params": best,
                "scaler_mean": scaler.mean, "scaler_std": scaler.std},
               MODEL_DIR / f"{kind}_move{n}.pt")
    print_metrics(kind, n, m)
    return m


def load_best(kind):
    with open(CV_DIR / f"{kind}_best_params.json") as f:
        return json.load(f)["best_params"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["mlp", "cnn", "all"], default="all")
    ap.add_argument("--stage", choices=["tune", "final", "all"], default="all")
    args = ap.parse_args()
    ensure_dirs()
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    print(f"device: {DEVICE} ({torch.cuda.get_device_name(0) if DEVICE.type == 'cuda' else 'cpu'})")
    for kind in (["mlp", "cnn"] if args.model == "all" else [args.model]):
        if args.stage in ("tune", "all"):
            tune(kind)
        if args.stage in ("final", "all"):
            best = load_best(kind)
            for n in CHECKPOINTS:
                fit_and_evaluate(kind, n, best)


if __name__ == "__main__":
    main()
