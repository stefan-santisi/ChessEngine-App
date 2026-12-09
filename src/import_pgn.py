"""Turn Lichess PGN games into training data."""
import argparse
import random
from pathlib import Path

import chess
import chess.pgn
import numpy as np
from tqdm import tqdm

from encoding import NUM_MOVES, encode_board, encode_move

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "encoded_lichess"

#deciding whether to keep a game
def keep_game(game, min_moves):
    """Return (True, None) if we want this game, else (False, reason)."""
    headers = game.headers
    if headers.get("Result") not in ("1-0", "0-1"):
        return False, "draw or unfinished"
    if "time forfeit" in headers.get("Termination", "").lower():
        return False, "time forfeit"
    if game.end().ply() < min_moves * 2:
        return False, "too short"
    return True, None



def encode_game(game, skip_opening):
    """Encode the WINNER's moves only. Returns lists of (packed board, move index)."""
    winner = chess.WHITE if game.headers["Result"] == "1-0" else chess.BLACK
    board = game.board()
    xs, ys = [], []
    for move in game.mainline_moves():
        if board.turn == winner and board.fullmove_number > skip_opening:
            xs.append(np.packbits(encode_board(board).reshape(-1)))   # 896 bits -> 112 bytes
            ys.append(encode_move(board, move))
        board.push(move)
    return xs, ys

#save the games
def save(name, xs, ys):
    X = np.array(xs, dtype=np.uint8)
    y = np.array(ys, dtype=np.int64)
    np.save(OUT_DIR / f"{name}_X.npy", X)
    np.save(OUT_DIR / f"{name}_y.npy", y)
    return len(y)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("pgn", nargs="+", help="one or more .pgn files")
    p.add_argument("--max-positions", type=int, default=1_000_000)
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--min-moves", type=int, default=20)
    p.add_argument("--skip-opening", type=int, default=5, help="ignore the first N moves of each game")
    args = p.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    train_x, train_y, val_x, val_y = [], [], [], []
    skipped, kept_games = {}, 0
    progress = tqdm(total=args.max_positions, unit="pos")

    for path in args.pgn:
        with open(path, encoding="utf-8", errors="replace") as f:
            while len(train_y) + len(val_y) < args.max_positions:
                game = chess.pgn.read_game(f)
                if game is None:                      # end of file
                    break
                ok, reason = keep_game(game, args.min_moves)
                if not ok:
                    skipped[reason] = skipped.get(reason, 0) + 1
                    continue
                xs, ys = encode_game(game, args.skip_opening)
                kept_games += 1
                if rng.random() < args.val_fraction:  # split by GAME
                    val_x += xs; val_y += ys
                else:
                    train_x += xs; train_y += ys
                progress.update(len(ys))
    progress.close()

    n_train = save("train", train_x, train_y)
    n_val = save("val", val_x, val_y)
    print(f"Games kept: {kept_games:,}   skipped: {skipped}")
    print(f"Positions:  {n_train:,} train, {n_val:,} val")
    print(f"Unique moves seen: {len(set(train_y))} of {NUM_MOVES}")
    print(f"Saved to {OUT_DIR}")

if __name__ == "__main__":
    main()