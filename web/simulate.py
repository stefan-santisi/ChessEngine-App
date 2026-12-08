"""Play many games between two players in the background and collect the results.

Player A is whoever plays White in game 1. With `alternate=True`, A and B swap
colours every game, so neither side gets White more often.
"""
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed

import chess

from players import PLAYERS

MAX_PLIES = 400            # stop endless shuffling; counts as a draw
WORKERS = min(4, os.cpu_count() or 1)
MAX_JOBS_KEPT = 20


class Cancelled(Exception):
    pass


def play_game(white, black, temperature, cancelled=lambda: False):
    """Play one full game. Returns (result, termination, plies)."""
    board = chess.Board()
    while board.ply() < MAX_PLIES and board.outcome(claim_draw=True) is None:
        if cancelled():
            raise Cancelled()
        player = white if board.turn == chess.WHITE else black
        move = player.choose(board, temperature)
        if move not in board.legal_moves:
            raise RuntimeError(f"{player.label} played an illegal move: {move}")
        board.push(move)

    outcome = board.outcome(claim_draw=True)
    if outcome is None:
        return "1/2-1/2", f"move limit ({MAX_PLIES} plies)", board.ply()
    return outcome.result(), outcome.termination.name.lower().replace("_", " "), board.ply()


class SimulationJob:
    def __init__(self, a_id, b_id, games, temperature, alternate):
        self.id = uuid.uuid4().hex[:12]
        self.a, self.b = PLAYERS[a_id], PLAYERS[b_id]
        self.games, self.temperature, self.alternate = games, temperature, alternate
        self.status = "running"              # running | done | cancelled | error
        self.error = None
        self.results = []
        self.started = time.time()
        self.finished = None
        self._cancel = threading.Event()
        self._lock = threading.Lock()

    def cancel(self):
        self._cancel.set()

    def _play(self, index):
        a_is_white = not (self.alternate and index % 2 == 1)
        white, black = (self.a, self.b) if a_is_white else (self.b, self.a)
        result, termination, plies = play_game(white, black, self.temperature, self._cancel.is_set)
        if result == "1/2-1/2":
            a_score = 0.5
        else:
            a_score = 1.0 if (result == "1-0") == a_is_white else 0.0
        return {"game": index + 1, "white": white.id, "black": black.id, "a_color": "white" if a_is_white else "black",
                "result": result, "termination": termination, "plies": plies, "a_score": a_score}

    def run(self):
        try:
            with ThreadPoolExecutor(max_workers=WORKERS) as pool:
                futures = [pool.submit(self._play, i) for i in range(self.games)]
                for future in as_completed(futures):
                    try:
                        game = future.result()
                    except Cancelled:
                        continue
                    with self._lock:
                        self.results.append(game)
            self.status = "cancelled" if self._cancel.is_set() else "done"
        except Exception as exc:              # a player crashed (e.g. Stockfish missing)
            self._cancel.set()
            self.status, self.error = "error", str(exc)
        self.finished = time.time()

    def to_dict(self):
        with self._lock:
            games = sorted(self.results, key=lambda g: g["game"])

        def tally(subset):
            return {"wins": sum(g["a_score"] == 1.0 for g in subset),
                    "draws": sum(g["a_score"] == 0.5 for g in subset),
                    "losses": sum(g["a_score"] == 0.0 for g in subset)}

        terminations = {}
        for g in games:
            terminations[g["termination"]] = terminations.get(g["termination"], 0) + 1
        score = sum(g["a_score"] for g in games)
        return {
            "id": self.id, "status": self.status, "error": self.error,
            "a": {"id": self.a.id, "label": self.a.label},
            "b": {"id": self.b.id, "label": self.b.label},
            "total": self.games, "done": len(games), "temperature": self.temperature, "alternate": self.alternate,
            "elapsed": round((self.finished or time.time()) - self.started, 1),
            "summary": {
                **tally(games),
                "score_pct": round(100 * score / len(games), 1) if games else None,
                "a_as_white": tally([g for g in games if g["a_color"] == "white"]),
                "a_as_black": tally([g for g in games if g["a_color"] == "black"]),
                "terminations": terminations,
                "avg_moves": round(sum(g["plies"] for g in games) / len(games) / 2, 1) if games else None,
            },
            "games": games,
        }


_jobs = {}
_jobs_lock = threading.Lock()


def start_job(a_id, b_id, games, temperature, alternate):
    job = SimulationJob(a_id, b_id, games, temperature, alternate)
    with _jobs_lock:
        _jobs[job.id] = job
        for old_id in list(_jobs)[:-MAX_JOBS_KEPT]:   # forget the oldest jobs
            _jobs[old_id].cancel()
            del _jobs[old_id]
    threading.Thread(target=job.run, daemon=True).start()
    return job


def get_job(job_id):
    with _jobs_lock:
        return _jobs.get(job_id)
