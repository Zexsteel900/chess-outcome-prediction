"""Logistic regression, RBF SVM and random forest on the 18 engineered features.

1. Tune (move 20 only): 5-fold stratified GridSearchCV on the training set, scored on
   macro-F1. The scaler sits inside a Pipeline so it is fit on training folds only.
   Saves results/cv/<model>_cv_results.csv and results/cv/<model>_best_params.json.
2. Final: refit with the best hyper-parameters on the full training set of each
   checkpoint (10, 20, 30), evaluate once on the test set, save metrics and predictions.

The SVM is tuned and trained on a stratified 20,000-game subsample of the training set
(kernel SVMs scale quadratically); its final fit uses probability=True for log-loss.

Usage:  python src/train_sklearn.py --model lr|svm|rf|all [--stage tune|final|all]
"""
import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from common import (CHECKPOINTS, CV_DIR, FEATURE_COLS, MODEL_DIR, SEED, TUNE_CHECKPOINT,
                    compute_metrics, ensure_dirs, load_checkpoint, print_metrics,
                    save_metrics, save_predictions, set_seed)

SVM_SUBSAMPLE = 20_000

GRIDS = {
    "lr": {"clf__C": [0.01, 0.1, 1, 10]},
    "svm": {"clf__C": [0.1, 1, 10], "clf__gamma": ["scale", 0.01, 0.1]},
    "rf": {"clf__n_estimators": [100, 300], "clf__max_depth": [10, 20, None]},
}
# n_jobs for GridSearchCV (outer) and for the estimator itself (inner)
PARALLEL = {"lr": (-1, None), "svm": (-1, None), "rf": (1, -1)}


def make_pipeline(model, final=False, inner_jobs=None):
    """Scaler + classifier pipeline with balanced class weights."""
    if model == "lr":
        clf = LogisticRegression(class_weight="balanced", max_iter=5000, random_state=SEED)
    elif model == "svm":
        clf = SVC(kernel="rbf", class_weight="balanced", probability=final,
                  cache_size=2000, random_state=SEED)
    elif model == "rf":
        clf = RandomForestClassifier(class_weight="balanced", n_jobs=inner_jobs,
                                     random_state=SEED)
    else:
        raise ValueError(model)
    return Pipeline([("scaler", StandardScaler()), ("clf", clf)])


def subsample(X, y, n, seed=SEED):
    """Stratified subsample of n rows (returns positional indices)."""
    if len(y) <= n:
        return np.arange(len(y))
    idx, _ = train_test_split(np.arange(len(y)), train_size=n, stratify=y, random_state=seed)
    return np.sort(idx)


def training_data(model, n, columns=FEATURE_COLS):
    """Training features/labels for checkpoint n (SVM: stratified 20k subsample)."""
    train = load_checkpoint(n, "train")
    X, y = train["X"][columns].to_numpy(dtype=np.float64), train["y"]
    if model == "svm":
        idx = subsample(X, y, SVM_SUBSAMPLE)
        X, y = X[idx], y[idx]
    return X, y


def tune(model, columns=FEATURE_COLS, tag=None, verbose=1):
    """Grid search at the tuning checkpoint. Returns (best_params, cv_results DataFrame)."""
    tag = tag or model
    X, y = training_data(model, TUNE_CHECKPOINT, columns)
    outer_jobs, inner_jobs = PARALLEL[model]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    search = GridSearchCV(make_pipeline(model, inner_jobs=inner_jobs), GRIDS[model],
                          scoring="f1_macro", cv=cv, n_jobs=outer_jobs, refit=False,
                          verbose=verbose)
    t0 = time.time()
    search.fit(X, y)
    res = pd.DataFrame(search.cv_results_)
    res.to_csv(CV_DIR / f"{tag}_cv_results.csv", index=False)
    best = {k.replace("clf__", ""): v for k, v in search.best_params_.items()}
    info = {"model": tag, "best_params": best, "best_cv_macro_f1": search.best_score_,
            "n_train": int(len(y)), "tune_checkpoint": TUNE_CHECKPOINT,
            "seconds": round(time.time() - t0, 1)}
    with open(CV_DIR / f"{tag}_best_params.json", "w") as f:
        json.dump(info, f, indent=2)
    print(f"[{tag}] best CV macro-F1 {search.best_score_:.4f} with {best} "
          f"({info['seconds']} s)")
    return best, res


def load_best(tag):
    with open(CV_DIR / f"{tag}_best_params.json") as f:
        return json.load(f)["best_params"]


def fit_and_evaluate(model, n, best, columns=FEATURE_COLS, tag=None, save=True):
    """Refit with the best parameters on checkpoint n's training set; evaluate on test."""
    tag = tag or model
    X, y = training_data(model, n, columns)
    pipe = make_pipeline(model, final=True, inner_jobs=-1)
    pipe.set_params(**{f"clf__{k}": v for k, v in best.items()})
    t0 = time.time()
    pipe.fit(X, y)
    fit_s = time.time() - t0
    test = load_checkpoint(n, "test")
    Xt = test["X"][columns].to_numpy(dtype=np.float64)
    y_pred, proba = pipe.predict(Xt), pipe.predict_proba(Xt)
    m = compute_metrics(test["y"], y_pred, proba)
    if save:
        save_predictions(tag, n, test["ids"], test["y"], y_pred, proba)
        save_metrics(tag, n, m, {"best_params": best, "n_train": int(len(y)),
                                 "fit_seconds": round(fit_s, 1)})
        if model in ("lr", "svm"):                       # RF models are GBs; not saved
            joblib.dump(pipe, MODEL_DIR / f"{tag}_move{n}.joblib")
    print_metrics(tag, n, m)
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["lr", "svm", "rf", "all"], default="all")
    ap.add_argument("--stage", choices=["tune", "final", "all"], default="all")
    args = ap.parse_args()
    ensure_dirs()
    set_seed()
    models = ["lr", "rf", "svm"] if args.model == "all" else [args.model]
    for model in models:
        if args.stage in ("tune", "all"):
            tune(model)
        if args.stage in ("final", "all"):
            best = load_best(model)
            for n in CHECKPOINTS:
                fit_and_evaluate(model, n, best)


if __name__ == "__main__":
    main()
