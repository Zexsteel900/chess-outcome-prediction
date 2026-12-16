"""Robustness check: apply the final October-trained models to games from another month.

Downloads are done separately with
    python src/download_small_lichess.py --month 2026-09 --games 50000 \
        --out data/raw/lichess_blitz_2026-09_50000.pgn
This script parses those games with the same code as build_dataset.py (own cache in
data/processed/sep/), builds the checkpoint features/tensors, and evaluates every final model
(trained on October data only; nothing is refit on September data) plus both baselines.
Random forests are not stored on disk (too large), so the RF is refit on the October
training set with the tuned parameters and the fixed seed, which reproduces the original
model exactly; the script checks this against the October test macro-F1.

Writes results/metrics/robustness.csv and results/figures/robustness.png.

Usage:  python src/robustness.py [--pgn PATH] [--workers 8]
"""
import argparse
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import build_dataset as bd
import train_torch as tt
from analysis import COLORS, MARKERS, MODELS, TEXT, TEXT2
from baselines import elo_expected_score
from common import (CHECKPOINTS, FEATURE_COLS, FIG_DIR, METRICS_DIR, MODEL_DIR, PARSED_CACHE,
                    RATING_COLS, RAW_DIR, PROC_DIR, compute_metrics, ensure_dirs, print_metrics,
                    set_seed)
from evaluate import MODEL_LABELS
from train_sklearn import fit_and_evaluate, load_best, make_pipeline, training_data

SEP_PGN = RAW_DIR / "lichess_blitz_2026-09_50000.pgn"
SEP_DIR = PROC_DIR / "sep"


def build_september(pgn, workers):
    """Parse (cached) and build checkpoint datasets for the robustness games."""
    SEP_DIR.mkdir(parents=True, exist_ok=True)
    cache = SEP_DIR / "parsed_games.csv"
    if cache.exists():
        parsed = pd.read_csv(cache, dtype={"game_id": str}, keep_default_na=False)
    else:
        parsed = bd.parse_pgn(pgn, workers)
        parsed.to_csv(cache, index=False)
    october = set(pd.read_csv(PARSED_CACHE, usecols=["game_id"], dtype={"game_id": str}).game_id)
    overlap = parsed.game_id.isin(october)
    print(f"September games: {len(parsed):,} ({overlap.sum()} overlap with October removed)")
    parsed = parsed[~overlap].reset_index(drop=True)
    data, counts = {}, [bd.class_count_row("all games", parsed.result.to_numpy())]
    for n in CHECKPOINTS:
        feats, boards = bd.build_checkpoint(parsed, n)
        data[n] = (feats, boards)
        counts.append(bd.class_count_row(f"move {n}", feats.result.to_numpy()))
    pd.DataFrame(counts).to_csv(METRICS_DIR / "robustness_class_counts.csv", index=False)
    return data


def torch_predict(kind, n, feats, boards):
    """Load a saved PyTorch model and return class probabilities for new positions."""
    ckpt = torch.load(MODEL_DIR / f"{kind}_move{n}.pt", map_location=tt.DEVICE, weights_only=False)
    model = tt.build_model(kind, ckpt["params"]).to(tt.DEVICE)
    model.load_state_dict(ckpt["state_dict"])
    scaler = tt.Standardizer()
    scaler.mean, scaler.std = ckpt["scaler_mean"], ckpt["scaler_std"]
    if kind == "mlp":
        inputs = {"x": feats[FEATURE_COLS].to_numpy(np.float64)}
    else:
        inputs = {"boards": boards, "ratings": feats[RATING_COLS].to_numpy(np.float64)}
    return tt.predict_proba(model, tt.to_tensors(kind, inputs, np.arange(len(feats)), scaler))


def refit_rf(n):
    """Refit the random forest exactly as in train_sklearn.py (fixed seed)."""
    best = load_best("rf")
    X, y = training_data("rf", n)
    pipe = make_pipeline("rf", final=True, inner_jobs=-1)
    pipe.set_params(**{f"clf__{k}": v for k, v in best.items()})
    pipe.fit(X, y)
    return pipe


def evaluate_month(data):
    rows = []
    for n in CHECKPOINTS:
        feats, boards = data[n]
        y = feats.result.to_numpy()
        X = feats[FEATURE_COLS].to_numpy(np.float64)
        preds = {"majority": (np.full(len(y), 2), None)}
        e = elo_expected_score(feats.white_elo.to_numpy(), feats.black_elo.to_numpy())
        preds["elo"] = (np.where(e > 0.5, 2, 0), None)
        for m in ("lr", "svm"):
            pipe = joblib.load(MODEL_DIR / f"{m}_move{n}.joblib")
            preds[m] = (pipe.predict(X), pipe.predict_proba(X))
        rf = refit_rf(n)
        preds["rf"] = (rf.predict(X), rf.predict_proba(X))
        for m in ("mlp", "cnn"):
            proba = torch_predict(m, n, feats, boards)
            preds[m] = (proba.argmax(1), proba)
        for m, (yp, proba) in preds.items():
            met = compute_metrics(y, yp, proba)
            print_metrics(m, n, met)
            rows.append({"model": m, "checkpoint": n, "macro_f1_sep": met["macro_f1"],
                         "accuracy_sep": met["accuracy"], "recall_draw_sep": met["recall_draw"],
                         "n_sep": len(y)})
    return pd.DataFrame(rows)


def compare_with_october(sep):
    octo = pd.read_csv(METRICS_DIR / "test_metrics.csv")[["model", "checkpoint", "macro_f1", "accuracy"]]
    octo = octo.rename(columns={"macro_f1": "macro_f1_oct", "accuracy": "accuracy_oct"})
    df = octo.merge(sep, on=["model", "checkpoint"])
    df["macro_f1_change"] = df.macro_f1_sep - df.macro_f1_oct
    df["accuracy_change"] = df.accuracy_sep - df.accuracy_oct
    df.to_csv(METRICS_DIR / "robustness.csv", index=False)
    pd.set_option("display.width", 200)
    print(df.round(4).to_string(index=False))
    return df


def plot(df):
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    lim = [df[["macro_f1_oct", "macro_f1_sep"]].min().min() - 0.01,
           df[["macro_f1_oct", "macro_f1_sep"]].max().max() + 0.01]
    ax.plot(lim, lim, color=TEXT2, lw=1.2, ls=(0, (6, 4)), label="no change")
    for m in MODELS:
        sub = df[df.model == m]
        ax.scatter(sub.macro_f1_oct, sub.macro_f1_sep, s=40, color=COLORS[m], marker=MARKERS[m],
                   edgecolor="white", linewidth=1.2, label=MODEL_LABELS[m], zorder=3)
    ax.set_xlabel("Test macro-F1, October 2026 (held-out)")
    ax.set_ylabel("Macro-F1, September 2026")
    ax.set_title("Robustness: October models on September games", fontsize=10, color=TEXT)
    ax.legend(fontsize=7.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "robustness.png", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pgn", default=str(SEP_PGN))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    ensure_dirs()
    set_seed()
    # sanity check: the refit RF reproduces the October test score
    with open(METRICS_DIR / "rf_move20.json") as f:
        original = json.load(f)["macro_f1"]
    reproduced = fit_and_evaluate("rf", 20, load_best("rf"), save=False)["macro_f1"]
    assert abs(original - reproduced) < 1e-9, (original, reproduced)
    data = build_september(args.pgn, args.workers)
    df = compare_with_october(evaluate_month(data))
    plot(df)


if __name__ == "__main__":
    main()
