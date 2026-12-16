"""Collect test metrics of every model/baseline and draw confusion matrices.

Reads results/metrics/<model>_move<N>.json (written by baselines.py, train_sklearn.py and
train_torch.py) and writes
    results/metrics/test_metrics.csv          one row per model x checkpoint
    results/metrics/test_macro_f1_table.csv   macro-F1 pivot (models x checkpoints)
    results/figures/confusion_move<N>.png     row-normalised confusion matrices

Usage:  python src/evaluate.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
import pandas as pd

from common import CHECKPOINTS, CLASS_NAMES, FIG_DIR, METRICS_DIR, ensure_dirs

# Single-hue sequential blue ramp (light -> dark) for confusion matrices.
SEQ_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", ["#ffffff", "#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e"])
plt.rcParams.update({"font.family": "Arial", "font.size": 9})

MODEL_ORDER = ["majority", "elo", "lr", "svm", "rf", "mlp", "cnn"]
MODEL_LABELS = {"majority": "Majority", "elo": "Elo", "lr": "Logistic reg.", "svm": "SVM (RBF)",
                "rf": "Random forest", "mlp": "MLP", "cnn": "CNN"}


def load_all_metrics():
    """All per-model JSON metric files as one DataFrame (main models only)."""
    rows = []
    for model in MODEL_ORDER:
        for n in CHECKPOINTS:
            path = METRICS_DIR / f"{model}_move{n}.json"
            if path.exists():
                with open(path) as f:
                    rows.append(json.load(f))
    return pd.DataFrame(rows)


def per_class_scores(cm):
    """Per-class F1, draw precision and share of draw predictions from a confusion matrix."""
    cm = np.asarray(cm, dtype=float)
    tp, pred, true = np.diag(cm), cm.sum(0), cm.sum(1)
    prec = np.divide(tp, pred, out=np.zeros(3), where=pred > 0)
    rec = np.divide(tp, true, out=np.zeros(3), where=true > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(3), where=(prec + rec) > 0)
    return {"precision_draw": prec[1], "f1_black": f1[0], "f1_draw": f1[1], "f1_white": f1[2],
            "pred_draw_share": pred[1] / cm.sum()}


def summary_tables(df):
    cols = ["model", "checkpoint", "macro_f1", "accuracy", "log_loss", "recall_black",
            "recall_draw", "recall_white", "precision_draw", "f1_black", "f1_draw",
            "f1_white", "pred_draw_share", "n_test"]
    df = df.copy()
    per_class = df["confusion_matrix"].apply(per_class_scores).apply(pd.Series)
    df[per_class.columns] = per_class
    table = df[cols].copy()
    table.to_csv(METRICS_DIR / "test_metrics.csv", index=False)
    pivot = table.pivot(index="model", columns="checkpoint", values="macro_f1")
    pivot = pivot.reindex([m for m in MODEL_ORDER if m in pivot.index])
    pivot.to_csv(METRICS_DIR / "test_macro_f1_table.csv")
    return table, pivot


def plot_confusions(df, n):
    """One row-normalised confusion matrix per model at checkpoint n."""
    sub = df[df.checkpoint == n].set_index("model")
    models = [m for m in MODEL_ORDER if m in sub.index and m != "majority"]
    ncol = 3
    nrow = int(np.ceil(len(models) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.2, 2.5 * nrow), squeeze=False)
    short = ["Black", "Draw", "White"]
    for ax in axes.flat[len(models):]:
        ax.axis("off")
    for ax, model in zip(axes.flat, models):
        cm = np.array(sub.loc[model, "confusion_matrix"], dtype=float)
        norm = cm / cm.sum(1, keepdims=True)
        ax.imshow(norm, cmap=SEQ_BLUE, vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if norm[i, j] > 0.55 else "#191919")
        ax.set_title(MODEL_LABELS[model], fontsize=9)
        ax.set_xticks(range(3), short, fontsize=7)
        ax.set_yticks(range(3), short, fontsize=7)
        ax.set_xlabel("Predicted", fontsize=8)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("True", fontsize=8)
    fig.suptitle(f"Test confusion matrices (row-normalised), move {n}", fontsize=10)
    fig.tight_layout(h_pad=1.5)
    fig.savefig(FIG_DIR / f"confusion_move{n}.png", dpi=200)
    plt.close(fig)


def main():
    ensure_dirs()
    df = load_all_metrics()
    table, pivot = summary_tables(df)
    pd.set_option("display.width", 160)
    print(table.round(4).to_string(index=False))
    print("\nTest macro-F1:")
    print(pivot.round(4).to_string())
    for n in CHECKPOINTS:
        if (df.checkpoint == n).any():
            plot_confusions(df, n)


if __name__ == "__main__":
    main()
