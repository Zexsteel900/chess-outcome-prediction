"""Shared constants, paths, data loading and metric helpers for every script."""
import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             log_loss, recall_score)

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
METRICS_DIR = RESULTS_DIR / "metrics"
FIG_DIR = RESULTS_DIR / "figures"
PRED_DIR = RESULTS_DIR / "predictions"
CV_DIR = RESULTS_DIR / "cv"
MODEL_DIR = RESULTS_DIR / "models"

PGN_PATH = RAW_DIR / "lichess_blitz_2026-10_200000.pgn"
PARSED_CACHE = PROC_DIR / "parsed_games.csv"
TRAIN_IDS = PROC_DIR / "train_ids.txt"
TEST_IDS = PROC_DIR / "test_ids.txt"

# ---------------------------------------------------------------- problem constants
SEED = 42
CHECKPOINTS = (10, 20, 30)
TUNE_CHECKPOINT = 20
CLASSES = (0, 1, 2)
CLASS_NAMES = ("Black win", "Draw", "White win")
RESULT_TO_LABEL = {"0-1": 0, "1/2-1/2": 1, "1-0": 2}

RATING_COLS = ["white_elo", "black_elo", "elo_diff"]
MATERIAL_COLS = ["white_mat", "black_mat", "mat_diff"]
COUNT_COLS = ["pawns_w", "knights_w", "bishops_w", "rooks_w", "queens_w",
              "pawns_b", "knights_b", "bishops_b", "rooks_b", "queens_b"]
STATE_COLS = ["legal_moves", "in_check"]
BOARD_COLS = MATERIAL_COLS + COUNT_COLS + STATE_COLS          # 15 board features
FEATURE_COLS = RATING_COLS + BOARD_COLS                       # all 18 features


def ensure_dirs():
    """Create every output directory used by the pipeline."""
    for d in (PROC_DIR, METRICS_DIR, FIG_DIR, PRED_DIR, CV_DIR, MODEL_DIR):
        d.mkdir(parents=True, exist_ok=True)


def set_seed(seed=SEED):
    """Fix python, numpy and (if available) torch seeds."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# ---------------------------------------------------------------- data loading
def features_path(n):
    return PROC_DIR / f"features_move{n}.csv"


def boards_path(n):
    return PROC_DIR / f"boards_move{n}.npy"


def read_ids(path):
    return set(Path(path).read_text().split())


def load_checkpoint(n, split, with_boards=False):
    """Return the rows of checkpoint n that belong to split ('train' or 'test').

    Returns a dict with keys: ids (np.array of str), X (DataFrame, 18 features),
    y (np.array int), and boards (uint8 array, n x 12 x 8 x 8) if requested.
    Rows of all arrays are aligned.
    """
    df = pd.read_csv(features_path(n), dtype={"game_id": str})
    ids = read_ids(TRAIN_IDS if split == "train" else TEST_IDS)
    mask = df["game_id"].isin(ids).to_numpy()
    out = {"ids": df.loc[mask, "game_id"].to_numpy(),
           "X": df.loc[mask, FEATURE_COLS].reset_index(drop=True),
           "y": df.loc[mask, "result"].to_numpy().astype(np.int64)}
    if with_boards:
        boards = np.load(boards_path(n), mmap_mode="r")
        out["boards"] = np.ascontiguousarray(boards[mask])
    return out


# ---------------------------------------------------------------- metrics
def compute_metrics(y_true, y_pred, proba=None):
    """All test metrics used in the report. proba may be None (e.g. Elo baseline)."""
    rec = recall_score(y_true, y_pred, labels=list(CLASSES), average=None, zero_division=0)
    m = {"macro_f1": f1_score(y_true, y_pred, labels=list(CLASSES), average="macro",
                              zero_division=0),
         "accuracy": accuracy_score(y_true, y_pred),
         "log_loss": (log_loss(y_true, np.clip(proba, 1e-15, 1), labels=list(CLASSES))
                      if proba is not None else None),
         "recall_black": rec[0], "recall_draw": rec[1], "recall_white": rec[2],
         "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(CLASSES)).tolist(),
         "n_test": int(len(y_true))}
    return m


def save_predictions(model_name, n, ids, y_true, y_pred, proba=None):
    """Save per-game test predictions (used later for McNemar's test)."""
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({"game_id": ids, "y_true": y_true, "y_pred": y_pred})
    if proba is not None:
        for k in CLASSES:
            df[f"p{k}"] = proba[:, k]
    df.to_csv(PRED_DIR / f"{model_name}_move{n}.csv", index=False)


def save_metrics(model_name, n, metrics, extra=None):
    """Write one model/checkpoint's test metrics to results/metrics/<model>_move<n>.json."""
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    record = {"model": model_name, "checkpoint": n, **metrics, **(extra or {})}
    with open(METRICS_DIR / f"{model_name}_move{n}.json", "w") as f:
        json.dump(record, f, indent=2, default=float)
    return record


def print_metrics(model_name, n, m):
    ll = f"{m['log_loss']:.4f}" if m.get("log_loss") is not None else "  n/a "
    print(f"[{model_name:>8s} | move {n:2d}] macroF1={m['macro_f1']:.4f} acc={m['accuracy']:.4f} "
          f"logloss={ll} recall(B/D/W)={m['recall_black']:.3f}/{m['recall_draw']:.3f}/"
          f"{m['recall_white']:.3f}")
