"""Majority-class and Elo expected-score baselines at every checkpoint.

Majority: always predicts the most frequent training class (White win).
Elo: E = 1 / (1 + 10^(-(white_elo - black_elo)/400)); predict White win if E > 0.5,
     else Black win. It never predicts a draw, so log-loss is not reported for it.

Usage:  python src/baselines.py
"""
import numpy as np

from common import (CHECKPOINTS, CLASSES, compute_metrics, ensure_dirs, load_checkpoint,
                    print_metrics, save_metrics, save_predictions)


def elo_expected_score(white_elo, black_elo):
    return 1.0 / (1.0 + 10.0 ** (-(white_elo - black_elo) / 400.0))


def majority_baseline(n, train, test):
    counts = np.bincount(train["y"], minlength=len(CLASSES))
    majority = int(np.argmax(counts))
    y_pred = np.full(len(test["y"]), majority)
    proba = np.tile(counts / counts.sum(), (len(test["y"]), 1))   # training class priors
    m = compute_metrics(test["y"], y_pred, proba)
    save_predictions("majority", n, test["ids"], test["y"], y_pred, proba)
    save_metrics("majority", n, m, {"predicted_class": majority})
    print_metrics("majority", n, m)


def elo_baseline(n, test):
    e = elo_expected_score(test["X"]["white_elo"].to_numpy(), test["X"]["black_elo"].to_numpy())
    y_pred = np.where(e > 0.5, 2, 0)
    m = compute_metrics(test["y"], y_pred, proba=None)
    save_predictions("elo", n, test["ids"], test["y"], y_pred)
    save_metrics("elo", n, m)
    print_metrics("elo", n, m)


def main():
    ensure_dirs()
    for n in CHECKPOINTS:
        train, test = load_checkpoint(n, "train"), load_checkpoint(n, "test")
        majority_baseline(n, train, test)
        elo_baseline(n, test)


if __name__ == "__main__":
    main()
