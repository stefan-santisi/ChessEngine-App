"""The opponents you can pick in the web app.

Every player has the same interface:
    player.choose(board, temperature) -> a legal chess.Move
    player.top_moves(board)           -> [(uci, probability), ...] or [] if it has none

Add a new opponent by writing a class like the ones below and listing it in PLAYERS.
"""
import queue
import random
from pathlib import Path

import chess

# src/ is already on sys.path (app.py puts it there)
from config import STOCKFISH_PATH
from engine import get_ai_move, top_moves


class MLPPlayer:
    id = "mlp"
    label = "My model (MLP v1)"
    uses_temperature = True

    def available(self):
        return True

    def choose(self, board, temperature=0.0):
        return get_ai_move(board, temperature=temperature)

    def top_moves(self, board, n=3):
        return top_moves(board, n)


class RandomPlayer:
    id = "random"
    label = "Random mover"
    uses_temperature = False

    def available(self):
        return True

    def choose(self, board, temperature=0.0):
        return random.choice(list(board.legal_moves))

    def top_moves(self, board, n=3):
        return []


class StockfishPlayer:
    """Stockfish with its strength limited to a given Elo.

    1320 is the lowest Elo Stockfish 16 allows. Each running game borrows an engine
    process from a small pool, so several games can run at once safely.
    """
    uses_temperature = False

    def __init__(self, elo=1320, movetime_ms=50):
        self.elo = elo
        self.movetime_ms = movetime_ms
        self.id = "stockfish"
        self.label = f"Stockfish ({elo} Elo)"
        self._pool = queue.LifoQueue()

    def available(self):
        return Path(STOCKFISH_PATH).exists()

    def _new_engine(self):
        from stockfish import Stockfish
        sf = Stockfish(path=STOCKFISH_PATH, parameters={"Threads": 1, "Hash": 16})
        sf.set_elo_rating(self.elo)          # turns on UCI_LimitStrength
        return sf

    def choose(self, board, temperature=0.0):
        try:
            sf = self._pool.get_nowait()
        except queue.Empty:
            sf = self._new_engine()
        try:
            sf.set_fen_position(board.fen())
            uci = sf.get_best_move_time(self.movetime_ms)
        except Exception:
            sf.send_quit_command()           # don't reuse a broken engine
            raise
        self._pool.put(sf)
        move = chess.Move.from_uci(uci)
        if move not in board.legal_moves:
            raise RuntimeError(f"Stockfish returned an illegal move: {uci}")
        return move

    def top_moves(self, board, n=3):
        return []


PLAYERS = {p.id: p for p in (MLPPlayer(), StockfishPlayer(elo=1320), RandomPlayer())}


def player_info():
    return [{"id": p.id, "label": p.label, "available": p.available(),
             "uses_temperature": p.uses_temperature} for p in PLAYERS.values()]
