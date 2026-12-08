"""Phase 4: turn the raw Stockfish games into training arrays.

Reads   data/raw/game_*.npy          (from generate_data.py)
Writes  data/encoded/train_X.npy, train_y.npy, val_X.npy, val_y.npy

X has shape (N, 896)  uint8  - encoded positions (flattened 14x8x8)
y has shape (N,)      int64  - move index 0-4671

Games are split 80/20 into train/validation BY GAME, so positions from the
same game never end up on both sides.

Usage:
    python3 src/build_dataset.py
    python3 src/build_dataset.py --val-fraction 0.1
"""
import argparse
import random
from pathlib import Path

import chess
import numpy as np
from tqdm import tqdm

from encoding import NUM_MOVES, encode_board, encode_move

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "data" / "encoded"


def encode_game(path):
    """Replay one game from the start and encode every (position, move).
    Returns (X, y) arrays, or None if the game file is broken."""
    pairs = np.load(path)
    board = chess.Board()
    xs, ys = [], []
    for fen, uci in pairs:
        move = chess.Move.from_uci(str(uci))
        if board.fen() != fen or move not in board.legal_moves:
            print(f"\nSkipping {path.name}: bad move {uci} at ply {board.ply()}")
            return None
        xs.append(encode_board(board).reshape(-1))  # 896 values
        ys.append(encode_move(board, move))
        board.push(move)
    if not xs:
        return None
    return np.stack(xs), np.array(ys, dtype=np.int64)


def build(files, name):
    xs, ys, skipped = [], [], 0
    for path in tqdm(files, desc=f"Encoding {name}", unit="game"):
        result = encode_game(path)
        if result is None:
            skipped += 1
            continue
        xs.append(result[0])
        ys.append(result[1])
    X = np.concatenate(xs)
    y = np.concatenate(ys)
    np.save(OUT_DIR / f"{name}_X.npy", X)
    np.save(OUT_DIR / f"{name}_y.npy", y)
    return X, y, skipped


def main():
    parser = argparse.ArgumentParser(description="Encode raw games into training arrays")
    parser.add_argument("--val-fraction", type=float, default=0.2, help="share of games used for validation")
    parser.add_argument("--seed", type=int, default=42, help="random seed for the train/val split")
    args = parser.parse_args()

    files = sorted(RAW_DIR.glob("game_*.npy"))
    if len(files) < 2:
        raise SystemExit(f"Need at least 2 games in {RAW_DIR}. Run generate_data.py first.")

    random.Random(args.seed).shuffle(files)
    n_val = max(1, int(len(files) * args.val_fraction))
    val_files, train_files = files[:n_val], files[n_val:]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    X_train, y_train, skip_t = build(train_files, "train")
    X_val, y_val, skip_v = build(val_files, "val")

    # sanity checks
    for X, y in [(X_train, y_train), (X_val, y_val)]:
        assert X.shape[0] == y.shape[0]
        assert X.shape[1] == 896
        assert y.min() >= 0 and y.max() < NUM_MOVES

    print()
    print(f"Games:      {len(train_files)} train, {len(val_files)} val ({skip_t + skip_v} skipped)")
    print(f"Positions:  {len(y_train):,} train, {len(y_val):,} val")
    print(f"Move classes seen: {len(np.unique(y_train))} of {NUM_MOVES}")
    print(f"Saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
