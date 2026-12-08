import argparse
import os
import random
from multiprocessing import Pool
from pathlib import Path

import chess
import numpy as np
from stockfish import Stockfish
from tqdm import tqdm

from config import STOCKFISH_PATH

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
MAX_MOVES = 500                  # safety cap per game (plies)
MOVE_WEIGHTS = [0.80, 0.15, 0.05]  # pick best / 2nd / 3rd move

_sf = None  # one Stockfish instance per worker process


def init_worker(depth):
    """Start a Stockfish engine in each worker process."""
    global _sf
    random.seed(os.getpid())
    _sf = Stockfish(path=STOCKFISH_PATH, depth=depth,
                    parameters={"Threads": 1, "Hash": 64})


def game_over(board):
    return (board.is_checkmate()
            or board.is_stalemate()
            or board.is_insufficient_material()
            or board.can_claim_threefold_repetition()
            or board.can_claim_fifty_moves())


def play_one_game():
    """Play one Stockfish vs Stockfish game. Returns a list of (fen, uci_move)."""
    board = chess.Board()
    pairs = []
    while not game_over(board) and len(pairs) < MAX_MOVES:
        _sf.set_fen_position(board.fen())
        top = _sf.get_top_moves(3)
        if not top:
            break
        weights = MOVE_WEIGHTS[:len(top)]
        move = random.choices(top, weights=weights)[0]["Move"]
        pairs.append((board.fen(), move))  # record BEFORE pushing
        board.push_uci(move)
    return pairs


def generate(game_number):
    """Play a game and save it. Skips numbers that already exist, so you can resume."""
    path = RAW_DIR / f"game_{game_number}.npy"
    if path.exists():
        return 0
    pairs = play_one_game()
    np.save(path, np.array(pairs, dtype=str))
    return len(pairs)


def main():
    parser = argparse.ArgumentParser(description="Generate Stockfish self-play games")
    parser.add_argument("--games", type=int, default=50, help="number of games to play")
    parser.add_argument("--start", type=int, default=0, help="first game number (for adding more later)")
    parser.add_argument("--workers", type=int, default=os.cpu_count(), help="parallel processes")
    parser.add_argument("--depth", type=int, default=10, help="Stockfish search depth")
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    numbers = range(args.start, args.start + args.games)

    total = 0
    with Pool(args.workers, initializer=init_worker, initargs=(args.depth,)) as pool:
        for n in tqdm(pool.imap_unordered(generate, numbers), total=args.games, unit="game"):
            total += n
    print(f"Done. {total} new positions saved to {RAW_DIR}")


if __name__ == "__main__":
    main()
