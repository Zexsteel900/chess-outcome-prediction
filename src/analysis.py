"""Analyses for the report: checkpoint curves, validation curves, ablation, McNemar.

1. Checkpoint comparison: test macro-F1 / accuracy / draw recall vs. move number,
   one line per model, baselines as dashed reference lines.
       results/figures/checkpoint_comparison.png
2. Validation curves: mean 5-fold CV macro-F1 for each value of each tuned
   hyper-parameter (best over the other hyper-parameters, +/- 1 std of the folds).
       results/figures/validation_curves.png
3. Feature-group ablation with logistic regression (C tuned by 5-fold CV at move 20 for
   each feature group, as for the main models): ratings only (3) vs. board only (15)
   vs. all 18, at every checkpoint.
       results/metrics/ablation.csv, results/figures/ablation.png
4. McNemar's test (chi-square with continuity correction) on paired test predictions
   between the best model (highest test macro-F1) and every other model, per checkpoint.
       results/metrics/mcnemar.csv
5. Fixed-population check: every checkpoint's predictions re-scored on the same test
   games (those lasting past move 30), so checkpoints differ only in board information.
       results/metrics/fixed_population.csv
6. 95% bootstrap confidence intervals (1,000 resamples of test games) for macro-F1, and
   paired-bootstrap intervals for the macro-F1 difference between the best model and each
   other model (McNemar's test compares accuracy; this compares the primary metric).
       results/metrics/macro_f1_bootstrap_ci.csv

Usage:  python src/analysis.py [--skip-ablation]
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.contingency_tables import mcnemar

from common import (BOARD_COLS, CHECKPOINTS, CV_DIR, FEATURE_COLS, FIG_DIR, METRICS_DIR,
                    PRED_DIR, RATING_COLS, ensure_dirs, set_seed)
from evaluate import MODEL_LABELS

# Validated categorical palette (fixed order) + marker shapes as secondary encoding.
MODELS = ["lr", "svm", "rf", "mlp", "cnn"]
COLORS = {"lr": "#257de0", "svm": "#f47230", "rf": "#00b894", "mlp": "#f2a600", "cnn": "#ee7fac"}
MARKERS = {"lr": "o", "svm": "s", "rf": "^", "mlp": "D", "cnn": "v"}
BASELINE_STYLE = {"majority": (0, (2, 2)), "elo": (0, (6, 4))}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"

plt.rcParams.update({
    "font.family": "Arial", "font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False, "savefig.bbox": "tight"})


def _line(ax, x, y, model):
    ax.plot(x, y, color=COLORS[model], lw=2, marker=MARKERS[model], ms=6.5,
            mec="white", mew=1.5, solid_capstyle="round", label=MODEL_LABELS[model])


# ---------------------------------------------------------------- 1. checkpoint curves
def checkpoint_plot():
    df = pd.read_csv(METRICS_DIR / "test_metrics.csv")
    panels = [("macro_f1", "Test macro-F1"), ("accuracy", "Test accuracy"),
              ("recall_draw", "Test draw recall")]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.1))
    for ax, (col, title) in zip(axes, panels):
        for base, ls in BASELINE_STYLE.items():
            sub = df[df.model == base].sort_values("checkpoint")
            ax.plot(sub.checkpoint, sub[col], color=TEXT2, lw=1.5, ls=ls,
                    label=f"{MODEL_LABELS[base]} baseline")
        for model in MODELS:
            sub = df[df.model == model].sort_values("checkpoint")
            if len(sub):
                _line(ax, sub.checkpoint, sub[col], model)
        ax.set_title(title, fontsize=10, color=TEXT)
        ax.set_xticks(CHECKPOINTS)
        ax.set_xlabel("Move number (checkpoint)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=7, bbox_to_anchor=(0.5, -0.08), fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "checkpoint_comparison.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- 2. validation curves
def _profile(res, param):
    """Best mean CV score (and its fold std) for each value of one hyper-parameter."""
    col = f"param_{param}"
    def label(v):
        if pd.isna(v):
            return "None"
        if isinstance(v, float) and v.is_integer() and v >= 1:
            return str(int(v))
        return str(v)
    vals = res[col].apply(label)
    rows = []
    for v in pd.unique(vals):
        sub = res[vals == v]
        best = sub.loc[sub.mean_test_score.idxmax()]
        rows.append((v, best.mean_test_score, best.std_test_score))
    return rows


def validation_curves():
    specs = []
    for model in MODELS:
        path = CV_DIR / f"{model}_cv_results.csv"
        if not path.exists():
            continue
        res = pd.read_csv(path)
        res.columns = [c.replace("param_clf__", "param_") for c in res.columns]
        params = [c[len("param_"):] for c in res.columns if c.startswith("param_") and c != "params"]
        specs += [(model, res, p) for p in params]
    ncol = 5
    nrow = int(np.ceil(len(specs) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(8.5, 1.75 * nrow), squeeze=False)
    for ax, (model, res, param) in zip(axes.flat, specs):
        prof = _profile(res, param)
        x = np.arange(len(prof))
        y = np.array([p[1] for p in prof])
        e = np.array([p[2] for p in prof])
        ax.fill_between(x, y - e, y + e, color=COLORS[model], alpha=0.12, lw=0)
        _line(ax, x, y, model)
        ax.set_xticks(x, [p[0] for p in prof], fontsize=8)
        ax.set_title(f"{MODEL_LABELS[model]}: {param}", fontsize=9, color=TEXT)
        ax.tick_params(axis="y", labelsize=7.5)
        ax.yaxis.set_major_locator(plt.MaxNLocator(4))
    for ax in axes.flat[len(specs):]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("CV macro-F1", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "validation_curves.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- 3. ablation
GROUPS = {"ratings only (3)": RATING_COLS, "board only (15)": BOARD_COLS,
          "all features (18)": FEATURE_COLS}
GROUP_COLORS = ["#257de0", "#f47230", "#00b894"]


def ablation():
    from train_sklearn import fit_and_evaluate, tune     # heavy import only when needed
    rows = []
    for g, (name, cols) in enumerate(GROUPS.items()):
        tag = f"ablation_lr_{['ratings', 'board', 'all'][g]}"
        best, _ = tune("lr", columns=cols, tag=tag, verbose=0)
        for n in CHECKPOINTS:
            m = fit_and_evaluate("lr", n, best, columns=cols, tag=tag, save=False)
            rows.append({"features": name, "n_features": len(cols), "checkpoint": n,
                         "C": best["C"], **{k: m[k] for k in ("macro_f1", "accuracy", "log_loss",
                                                              "recall_black", "recall_draw",
                                                              "recall_white")}})
    df = pd.DataFrame(rows)
    df.to_csv(METRICS_DIR / "ablation.csv", index=False)
    print(df.round(4).to_string(index=False))
    return df


def ablation_plot(df):
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.9))
    width = 0.26
    for ax, (col, title) in zip(axes, [("macro_f1", "Test macro-F1"), ("accuracy", "Test accuracy")]):
        for g, name in enumerate(GROUPS):
            sub = df[df.features == name].sort_values("checkpoint")
            x = np.arange(len(CHECKPOINTS)) + (g - 1) * (width + 0.02)
            bars = ax.bar(x, sub[col], width=width, color=GROUP_COLORS[g], label=name)
            ax.bar_label(bars, fmt="%.3f", fontsize=6.5, color=TEXT, padding=2)
        ax.set_xticks(np.arange(len(CHECKPOINTS)), [f"move {n}" for n in CHECKPOINTS])
        ax.set_title(title, fontsize=10, color=TEXT)
        ax.set_ylim(0, df[col].max() * 1.12)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06), fontsize=8)
    fig.suptitle("Feature-group ablation, logistic regression", fontsize=10, color=TEXT)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "ablation.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- 5. fixed population
def fixed_population():
    """Re-score each checkpoint's test predictions on the SAME games: those that reach
    move 30 (present at all three checkpoints). Separates 'more board information' from
    'different (longer) games' when comparing checkpoints."""
    from sklearn.metrics import accuracy_score, f1_score
    preds = {(m, n): pd.read_csv(PRED_DIR / f"{m}_move{n}.csv", dtype={"game_id": str})
             .set_index("game_id")
             for m in ["majority", "elo"] + MODELS for n in CHECKPOINTS
             if (PRED_DIR / f"{m}_move{n}.csv").exists()}
    common = set(preds[("elo", max(CHECKPOINTS))].index)
    for (m, n), p in preds.items():
        common &= set(p.index)
    common = sorted(common)
    rows = []
    for (m, n), p in preds.items():
        p = p.loc[common]
        rows.append({"model": m, "checkpoint": n, "n_games": len(common),
                     "macro_f1": f1_score(p.y_true, p.y_pred, labels=[0, 1, 2], average="macro"),
                     "accuracy": accuracy_score(p.y_true, p.y_pred)})
    df = pd.DataFrame(rows)
    df.to_csv(METRICS_DIR / "fixed_population.csv", index=False)
    print(df.pivot(index="model", columns="checkpoint", values="macro_f1").round(4).to_string())
    return df


# ---------------------------------------------------------------- 6. bootstrap CIs
def _macro_f1_fast(yt, yp):
    """Macro-F1 over the 3 classes from a bincount confusion matrix (fast for bootstrap)."""
    cm = np.bincount(yt * 3 + yp, minlength=9).reshape(3, 3).astype(float)
    tp = np.diag(cm)
    denom = cm.sum(0) + cm.sum(1)
    f1 = np.divide(2 * tp, denom, out=np.zeros(3), where=denom > 0)
    return f1.mean()


def bootstrap_ci(n_boot=1000, seed=42):
    """95% percentile bootstrap intervals for test macro-F1 (resampling test games)."""
    from sklearn.metrics import f1_score
    rng = np.random.default_rng(seed)
    rows = []
    for n in CHECKPOINTS:
        files = {m: PRED_DIR / f"{m}_move{n}.csv" for m in ["majority", "elo"] + MODELS}
        files = {m: f for m, f in files.items() if f.exists()}
        first = pd.read_csv(next(iter(files.values())))
        idx = [rng.integers(0, len(first), len(first)) for _ in range(n_boot)]
        boot, point = {}, {}
        for m, f in files.items():
            p = pd.read_csv(f, dtype={"game_id": str})
            assert (p.game_id.to_numpy() == first.game_id.astype(str).to_numpy()).all()
            yt, yp = p.y_true.to_numpy(), p.y_pred.to_numpy()
            boot[m] = np.array([_macro_f1_fast(yt[i], yp[i]) for i in idx])
            point[m] = f1_score(yt, yp, labels=[0, 1, 2], average="macro")
        best = max((m for m in MODELS if m in point), key=point.get)
        for m in files:
            diff = boot[best] - boot[m]                  # paired: same resampled games
            rows.append({"model": m, "checkpoint": n, "macro_f1": point[m],
                         "ci_low": np.percentile(boot[m], 2.5),
                         "ci_high": np.percentile(boot[m], 97.5),
                         "best_model": best, "diff_vs_best": point[best] - point[m],
                         "diff_ci_low": np.percentile(diff, 2.5),
                         "diff_ci_high": np.percentile(diff, 97.5)})
    df = pd.DataFrame(rows)
    df.to_csv(METRICS_DIR / "macro_f1_bootstrap_ci.csv", index=False)
    print(df.round(4).to_string(index=False))
    return df


# ---------------------------------------------------------------- 4. McNemar
def mcnemar_tests():
    metrics = pd.read_csv(METRICS_DIR / "test_metrics.csv")
    rows = []
    for n in CHECKPOINTS:
        sub = metrics[(metrics.checkpoint == n) & metrics.model.isin(MODELS)]
        best = sub.loc[sub.macro_f1.idxmax(), "model"]
        preds = {m: pd.read_csv(PRED_DIR / f"{m}_move{n}.csv", dtype={"game_id": str})
                 .set_index("game_id") for m in metrics[metrics.checkpoint == n].model}
        ref = preds[best]
        ok_best = (ref.y_pred == ref.y_true).to_numpy()
        for other, p in preds.items():
            if other == best:
                continue
            p = p.loc[ref.index]                          # align on game ID
            ok_other = (p.y_pred == p.y_true).to_numpy()
            table = [[np.sum(ok_best & ok_other), np.sum(ok_best & ~ok_other)],
                     [np.sum(~ok_best & ok_other), np.sum(~ok_best & ~ok_other)]]
            res = mcnemar(table, exact=False, correction=True)
            rows.append({"checkpoint": n, "best_model": best, "other_model": other,
                         "both_correct": table[0][0], "best_only_correct": table[0][1],
                         "other_only_correct": table[1][0], "both_wrong": table[1][1],
                         "acc_best": ok_best.mean(), "acc_other": ok_other.mean(),
                         "chi2": res.statistic, "p_value": res.pvalue,
                         "significant_0.05": res.pvalue < 0.05})
    df = pd.DataFrame(rows)
    df.to_csv(METRICS_DIR / "mcnemar.csv", index=False)
    pd.set_option("display.width", 200)
    print(df.to_string(index=False))
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-ablation", action="store_true")
    args = ap.parse_args()
    ensure_dirs()
    set_seed()
    checkpoint_plot()
    validation_curves()
    if not args.skip_ablation:
        ablation_plot(ablation())
    mcnemar_tests()
    fixed_population()
    bootstrap_ci()


if __name__ == "__main__":
    main()
