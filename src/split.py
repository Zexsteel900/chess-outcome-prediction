"""Game-level stratified 80/20 train/test split, made once and reused at every checkpoint.

The split is made over ALL parsed games (stratified by result, random_state=42), so a
game is in the same set at moves 10, 20 and 30. Writes
    data/processed/train_ids.txt, data/processed/test_ids.txt
    results/metrics/class_counts_split.csv   (class counts per checkpoint and split)

Usage:  python src/split.py
"""
import pandas as pd
from sklearn.model_selection import train_test_split

from common import (CHECKPOINTS, METRICS_DIR, PARSED_CACHE, SEED, TEST_IDS, TRAIN_IDS,
                    ensure_dirs, features_path)
from build_dataset import class_count_row


def make_split():
    """Split all parsed games and save the ID lists. Returns (train_ids, test_ids) as sets."""
    games = pd.read_csv(PARSED_CACHE, usecols=["game_id", "result"], dtype={"game_id": str})
    train_ids, test_ids = train_test_split(games["game_id"], test_size=0.2,
                                           stratify=games["result"], random_state=SEED)
    TRAIN_IDS.write_text("\n".join(sorted(train_ids)) + "\n")
    TEST_IDS.write_text("\n".join(sorted(test_ids)) + "\n")
    print(f"train: {len(train_ids):,} games, test: {len(test_ids):,} games")
    return set(train_ids), set(test_ids), games


def split_counts(train_ids, test_ids, games):
    """Class counts for every checkpoint x split (for the report's dataset table)."""
    rows = []
    for name, ids in (("train", train_ids), ("test", test_ids)):
        rows.append(class_count_row(f"all games / {name}",
                                    games.loc[games.game_id.isin(ids), "result"].to_numpy()))
    for n in CHECKPOINTS:
        df = pd.read_csv(features_path(n), usecols=["game_id", "result"], dtype={"game_id": str})
        for name, ids in (("train", train_ids), ("test", test_ids)):
            rows.append(class_count_row(f"move {n} / {name}",
                                        df.loc[df.game_id.isin(ids), "result"].to_numpy()))
    return pd.DataFrame(rows)


def main():
    ensure_dirs()
    train_ids, test_ids, games = make_split()
    assert not train_ids & test_ids
    table = split_counts(train_ids, test_ids, games)
    table.to_csv(METRICS_DIR / "class_counts_split.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
