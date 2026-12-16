"""Build the per-checkpoint datasets from the raw PGN.

Stage 1 (cached): every game is parsed once with python-chess. For each game we keep
the game ID, both ratings, the result, the number of half-moves, and the FEN of the
board after 2N half-moves for each checkpoint N in {10, 20, 30}. The cache is
data/processed/parsed_games.csv; it is reused on later runs unless --force is given.

Stage 2: for each checkpoint N, games with MORE than 2N half-moves are kept (play
continues past the checkpoint, so no finished position is used). For each we compute
the 18 engineered features and the 12x8x8 uint8 board tensor and save
    data/processed/features_move{N}.csv   (game_id, 18 features, result)
    data/processed/boards_move{N}.npy     (n, 12, 8, 8) uint8, rows aligned with the CSV
Class counts per checkpoint are printed and saved to results/metrics/class_counts.csv.

Usage:  python src/build_dataset.py [--pgn PATH] [--force] [--workers 8]
"""
import argparse
import io
import time
from multiprocessing import Pool

import chess
import chess.pgn
import numpy as np
import pandas as pd

from common import (CHECKPOINTS, CLASS_NAMES, FEATURE_COLS, METRICS_DIR, PARSED_CACHE,
                    PGN_PATH, RESULT_TO_LABEL, boards_path, ensure_dirs, features_path)

PIECE_VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
PIECE_NAMES = {chess.PAWN: "pawns", chess.KNIGHT: "knights", chess.BISHOP: "bishops",
               chess.ROOK: "rooks", chess.QUEEN: "queens"}


# ---------------------------------------------------------------- stage 1: parse
def iter_raw_games(path):
    """Yield the raw text of each game in a PGN file (split on '[Event ' lines)."""
    lines = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("[Event ") and lines:
                yield "".join(lines)
                lines = []
            lines.append(line)
    if lines:
        yield "".join(lines)


def parse_game(raw_text):
    """Parse one game with python-chess. Returns a dict, or None if the game is skipped.

    Skipped: non-standard start (FEN/Variant header), unparsable moves, unknown result.
    """
    game = chess.pgn.read_game(io.StringIO(raw_text))
    if game is None or game.errors:
        return None
    h = game.headers
    if "FEN" in h or "Variant" in h or h.get("Result") not in RESULT_TO_LABEL:
        return None
    record = {"game_id": h.get("Site", "").rstrip("/").split("/")[-1],
              "white_elo": int(h["WhiteElo"]), "black_elo": int(h["BlackElo"]),
              "result": RESULT_TO_LABEL[h["Result"]]}
    targets = {2 * n: n for n in CHECKPOINTS}           # half-move count -> checkpoint
    board = game.board()
    n_plies = 0
    for move in game.mainline_moves():
        board.push(move)
        n_plies += 1
        if n_plies in targets:
            record[f"fen_{targets[n_plies]}"] = board.fen()
    record["n_plies"] = n_plies
    for n in CHECKPOINTS:
        record.setdefault(f"fen_{n}", "")
    return record


def parse_pgn(pgn_path, workers):
    """Parse all games in parallel and return a DataFrame (one row per kept game)."""
    t0 = time.time()
    records, skipped = [], 0
    with Pool(workers) as pool:
        for i, rec in enumerate(pool.imap(parse_game, iter_raw_games(pgn_path), chunksize=200), 1):
            if rec is None:
                skipped += 1
            else:
                records.append(rec)
            if i % 25_000 == 0:
                print(f"  parsed {i:,} games ({time.time() - t0:.0f} s)")
    df = pd.DataFrame(records)
    n_dup = df.duplicated("game_id").sum()
    df = df.drop_duplicates("game_id").reset_index(drop=True)
    print(f"Parsed {len(df):,} games in {time.time() - t0:.0f} s "
          f"(skipped {skipped} invalid/non-standard, {n_dup} duplicate IDs)")
    return df


def load_or_parse(pgn_path, force, workers):
    """Return the parsed-game table, using the cache when available."""
    if PARSED_CACHE.exists() and not force:
        print(f"Using cached parse: {PARSED_CACHE}")
        return pd.read_csv(PARSED_CACHE, dtype={"game_id": str}, keep_default_na=False)
    df = parse_pgn(pgn_path, workers)
    df.to_csv(PARSED_CACHE, index=False)
    print(f"Saved parse cache -> {PARSED_CACHE.relative_to(PARSED_CACHE.parents[2])}")
    return df


# ---------------------------------------------------------------- stage 2: features
def board_features(board):
    """The 15 board features (material, piece counts, legal moves, check) of a position."""
    f = {}
    mat = {chess.WHITE: 0, chess.BLACK: 0}
    for color, suffix in ((chess.WHITE, "w"), (chess.BLACK, "b")):
        for ptype, name in PIECE_NAMES.items():
            count = len(board.pieces(ptype, color))
            f[f"{name}_{suffix}"] = count
            mat[color] += count * PIECE_VALUES[ptype]
    f["white_mat"], f["black_mat"] = mat[chess.WHITE], mat[chess.BLACK]
    f["mat_diff"] = mat[chess.WHITE] - mat[chess.BLACK]
    f["legal_moves"] = board.legal_moves.count()
    f["in_check"] = int(board.is_check())
    return f


def board_tensor(board):
    """12x8x8 uint8 one-hot board: channel = (piece_type-1) + (0 if white else 6)."""
    t = np.zeros((12, 8, 8), dtype=np.uint8)
    for sq, piece in board.piece_map().items():
        ch = (piece.piece_type - 1) + (0 if piece.color == chess.WHITE else 6)
        t[ch, chess.square_rank(sq), chess.square_file(sq)] = 1
    return t


def build_checkpoint(parsed, n):
    """Compute features + tensors for checkpoint n; return (features DataFrame, boards array)."""
    games = parsed[parsed["n_plies"] > 2 * n].reset_index(drop=True)
    rows, boards = [], np.zeros((len(games), 12, 8, 8), dtype=np.uint8)
    for i, g in enumerate(games.itertuples(index=False)):
        board = chess.Board(getattr(g, f"fen_{n}"))
        assert board.turn == chess.WHITE and board.fullmove_number == n + 1
        row = {"game_id": g.game_id, "white_elo": g.white_elo, "black_elo": g.black_elo,
               "elo_diff": g.white_elo - g.black_elo, **board_features(board),
               "result": g.result}
        rows.append(row)
        boards[i] = board_tensor(board)
    feats = pd.DataFrame(rows, columns=["game_id"] + FEATURE_COLS + ["result"])
    return feats, boards


def class_count_row(name, labels):
    counts = np.bincount(labels, minlength=3)
    row = {"set": name, "n": int(counts.sum())}
    for k, cname in enumerate(CLASS_NAMES):
        row[cname] = int(counts[k])
        row[f"{cname} %"] = round(100 * counts[k] / counts.sum(), 2)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pgn", default=str(PGN_PATH))
    ap.add_argument("--force", action="store_true", help="re-parse even if the cache exists")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    ensure_dirs()

    parsed = load_or_parse(args.pgn, args.force, args.workers)
    counts = [class_count_row("all games", parsed["result"].to_numpy())]
    for n in CHECKPOINTS:
        t0 = time.time()
        feats, boards = build_checkpoint(parsed, n)
        feats.to_csv(features_path(n), index=False)
        np.save(boards_path(n), boards)
        counts.append(class_count_row(f"move {n}", feats["result"].to_numpy()))
        print(f"move {n}: {len(feats):,} positions, boards {boards.shape} "
              f"({time.time() - t0:.0f} s)")

    table = pd.DataFrame(counts)
    table.to_csv(METRICS_DIR / "class_counts.csv", index=False)
    print("\nClass counts per checkpoint:")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
