# Predicting Chess Game Outcomes from Board Positions

CS 6140 Machine Learning (Northeastern University, Khoury College), final project — Jeet Narkhede.

Three-class classification (0 = Black win, 1 = Draw, 2 = White win) of rated Lichess blitz
games from the board position after N full moves (N = 10, 20, 30) plus both players'
pre-game ratings. We compare two baselines (majority class, Elo expected score), three
scikit-learn models (logistic regression, RBF SVM, random forest) on 18 engineered
features, and two PyTorch networks (an MLP on the same features and a CNN on the raw
12×8×8 board plus the ratings).

Repository: https://github.com/Zexsteel900/chess-outcome-prediction

## Setup

```bash
git clone https://github.com/Zexsteel900/chess-outcome-prediction.git
cd chess-outcome-prediction
```

Tested on Windows 11, Anaconda Python 3.13, NVIDIA RTX 5060 Laptop GPU (CUDA 13.0 build of
PyTorch). The code also runs on CPU (the CNN cross-validation is then much slower).

```bash
# 1. PyTorch from the wheel index that matches your GPU/driver (RTX 50-series needs CUDA >= 12.8)
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
# 2. everything else
pip install -r requirements.txt
```

Check the GPU with `python -c "import torch; print(torch.cuda.is_available())"`.

## Reproducing the results

Run every command from the repository root, in this order. Approximate run times are for
the machine above.

| Step | Command | Output | Time |
|---|---|---|---|
| 1. Download data | `python src/download_small_lichess.py --month 2026-10 --games 200000 --out data/raw/lichess_blitz_2026-10_200000.pgn` | 200,000 filtered blitz games (≈480 MB PGN) | depends on network |
| 2. Build dataset | `python src/build_dataset.py` | `data/processed/parsed_games.csv` (parse cache), `features_move{10,20,30}.csv`, `boards_move{10,20,30}.npy`, `results/metrics/class_counts.csv` | ≈2 min |
| 3. Train/test split | `python src/split.py` | `data/processed/{train,test}_ids.txt`, `results/metrics/class_counts_split.csv` | seconds |
| 4. Baselines | `python src/baselines.py` | majority + Elo metrics | seconds |
| 5. Classical models | `python src/train_sklearn.py --model all` | LR, RF, SVM: CV results + test metrics | ≈10 min |
| 6. Neural networks | `python src/train_torch.py --model all` | MLP, CNN: CV results + test metrics | ≈30 min on GPU |
| 7. Collect metrics | `python src/evaluate.py` | `results/metrics/test_metrics.csv`, confusion matrices | seconds |
| 8. Analyses | `python src/analysis.py` | checkpoint plot, validation curves, ablation, McNemar, fixed-population check, bootstrap CIs | ≈20 s |
| 9. Robustness data (optional) | `python src/download_small_lichess.py --month 2026-09 --games 50000 --out data/raw/lichess_blitz_2026-09_50000.pgn` | 50,000 September 2026 games | ≈1–2 min |
| 10. Robustness check (optional) | `python src/robustness.py` | October models evaluated on September games: `results/metrics/robustness.csv`, `results/figures/robustness.png` | ≈3 min |

`train_sklearn.py` and `train_torch.py` accept `--model` (one model or `all`) and
`--stage tune|final|all`, so tuning and the final fits can be run separately
(`--stage final` reuses `results/cv/<model>_best_params.json`).

The download script keeps the *first* 200,000 games of the October 2026 archive that pass
its filters, so the dataset is deterministic. All random steps use seed 42; scikit-learn
results reproduce exactly, while GPU training can differ in the last digits across
hardware/driver versions. Steps 5 and 6 are independent and can run at the same time
(CPU vs. GPU).

## Main results (test set, from `results/metrics/`)

| Model | Macro-F1 move 10 | move 20 | move 30 | Accuracy move 30 |
|---|---|---|---|---|
| Majority class | 0.221 | 0.218 | 0.215 | 47.6% |
| Elo expected score | 0.359 | 0.357 | 0.353 | 51.1% |
| Logistic regression | 0.340 | 0.405 | 0.452 | 51.6% |
| SVM (RBF, 20k subsample) | 0.346 | 0.402 | 0.458 | 53.1% |
| Random forest | **0.379** | **0.428** | 0.464 | **62.6%** |
| MLP | 0.369 | 0.405 | **0.476** | 55.3% |
| CNN (raw board + ratings) | 0.347 | 0.405 | 0.453 | 51.7% |

Predictability rises with the move number (also on a fixed set of games that reach move 30),
the CNN does not beat the feature-based models, and all differences to the best model are
significant (McNemar's test and paired bootstrap; see `mcnemar.csv`,
`macro_f1_bootstrap_ci.csv`). Scores on September 2026 games are within ±0.006 macro-F1.

## Pipeline and design decisions

* **Data filters** (download script): event contains "Blitz"; result in {1-0, 0-1, ½-½};
  numeric ratings; termination "Normal" or "Time forfeit"; duplicate game IDs removed.
  `build_dataset.py` also skips games with a `FEN` or `Variant` header.
* **Checkpoints**: checkpoint N is the board after 2N half-moves (White to move). A game is
  used at checkpoint N only if it has more than 2N half-moves, so no finished position is
  ever an input.
* **Features (18)**: `white_elo, black_elo, elo_diff`; `white_mat, black_mat, mat_diff`
  (P=1, N=B=3, R=5, Q=9); counts of pawns/knights/bishops/rooks/queens per side;
  `legal_moves`; `in_check`. No post-game information (rating changes, termination, game
  length, clocks) is used.
* **Board tensor**: 12 binary 8×8 planes, channel = (piece type − 1) + 6·[black], stored as
  uint8.
* **Split**: one stratified 80/20 split of all 200,000 games by game (seed 42), reused at
  every checkpoint. The test set is only used for the final evaluation.
* **Tuning**: 5-fold stratified CV on the move-20 training set, scored on macro-F1; the best
  hyper-parameters are reused at moves 10 and 30. Scalers are fit inside each training fold.
  The SVM is tuned and trained on a stratified 20,000-game subsample.
* **Class imbalance**: `class_weight="balanced"` (sklearn) and a class-weighted
  `CrossEntropyLoss` (PyTorch).
* **Neural-network early stopping**: inside every CV fold (and in the final fit) 10 % of the
  training portion is held out for early stopping on the weighted validation loss
  (patience 5, max 40 epochs); the CV validation fold is only used for scoring.

## Repository layout

```
src/
  common.py                 paths, constants, data loading, metric helpers
  download_small_lichess.py stream the Lichess archive and keep the first N clean blitz games
  build_dataset.py          parse PGN once (cached), checkpoint features + board tensors
  split.py                  game-level stratified train/test split (ID lists)
  baselines.py              majority-class and Elo expected-score baselines
  train_sklearn.py          logistic regression, RBF SVM, random forest (GridSearchCV)
  train_torch.py            MLP and CNN with 5-fold CV and early stopping (PyTorch)
  evaluate.py               test-metric tables and confusion matrices
  analysis.py               checkpoint plot, validation curves, ablation, McNemar tests,
                            fixed-population check, bootstrap confidence intervals
  robustness.py             evaluate the final models on games from another month
results/
  metrics/                  test metrics (JSON per model/checkpoint, CSV summaries), class
                            counts, ablation, McNemar, bootstrap CIs, fixed population,
                            robustness
  cv/                       cv_results and best hyper-parameters for every model
  figures/                  all figures (PNG)
  *.log                     logs of the runs reported in the paper
data/                       (not committed) raw PGN and processed datasets
```

`results/models/` (fitted models) and `results/predictions/` (per-game test predictions
used for McNemar's test) are regenerated by steps 5–6 and are not committed.
