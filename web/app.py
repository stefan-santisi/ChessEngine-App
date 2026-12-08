"""Web UI for playing against the trained engine.

Run:  source .venv/bin/activate && python3 web/app.py
Then open http://127.0.0.1:5000
"""
import sys
from pathlib import Path

import chess
from flask import Flask, jsonify, request, send_from_directory

ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
sys.path.insert(0, str(ROOT / "src"))

from engine import load_model  # noqa: E402
from players import PLAYERS, player_info  # noqa: E402
import simulate  # noqa: E402

MAX_SIM_GAMES = 500

app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="/static")


def _result(board):
    """'1-0' / '0-1' / '1/2-1/2' if the game is over, else None."""
    if board.is_game_over(claim_draw=True):
        return board.result(claim_draw=True)
    return None


def _temperature(data):
    """Read 'temperature' from the request, clamped to [0, 1]. Raises ValueError if it isn't a number."""
    temperature = data.get("temperature", 0.0)
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise ValueError("'temperature' must be a number")
    return min(max(float(temperature), 0.0), 1.0)


def _player(player_id):
    """Look up an available player. Raises ValueError with a message for the client."""
    player = PLAYERS.get(player_id)
    if player is None:
        raise ValueError(f"Unknown player {player_id!r}. Choose from: {', '.join(PLAYERS)}")
    if not player.available():
        raise ValueError(f"{player.label} is not available on this machine")
    return player


@app.get("/")
def index():
    return send_from_directory(STATIC_DIR, "index.html")


@app.get("/players")
def players():
    return jsonify(player_info())


@app.post("/move")
def move():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Request body must be JSON"), 400

    fen = data.get("fen")
    if not isinstance(fen, str) or not fen.strip():
        return jsonify(error="Missing 'fen'"), 400
    try:
        board = chess.Board(fen)
    except ValueError as exc:
        return jsonify(error=f"Invalid FEN: {exc}"), 400
    if not board.is_valid():
        return jsonify(error=f"Invalid FEN: illegal position ({board.status()!r})"), 400

    try:
        temperature = _temperature(data)
        player = _player(data.get("player", "mlp"))
    except ValueError as exc:
        return jsonify(error=str(exc)), 400

    if board.is_game_over(claim_draw=True):
        return jsonify(move=None, fen=board.fen(), top_moves=[],
                       game_over=True, result=_result(board))

    tops = []
    for uci, prob in player.top_moves(board, 3):
        tops.append({"uci": uci, "san": board.san(chess.Move.from_uci(uci)), "prob": prob})

    ai_move = player.choose(board, temperature)
    board.push(ai_move)
    result = _result(board)
    return jsonify(move=ai_move.uci(), fen=board.fen(), top_moves=tops,
                   game_over=result is not None, result=result)


@app.post("/simulate")
def start_simulation():
    """Body: {"white": "mlp", "black": "random", "games": 50, "temperature": 0.3, "alternate": true}"""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Request body must be JSON"), 400
    try:
        a = _player(data.get("white"))
        b = _player(data.get("black"))
        temperature = _temperature(data)
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    games = data.get("games", 50)
    if isinstance(games, bool) or not isinstance(games, int) or not 1 <= games <= MAX_SIM_GAMES:
        return jsonify(error=f"'games' must be a whole number from 1 to {MAX_SIM_GAMES}"), 400

    job = simulate.start_job(a.id, b.id, games, temperature, bool(data.get("alternate", True)))
    return jsonify(job.to_dict()), 202


@app.get("/simulate/<job_id>")
def simulation_status(job_id):
    job = simulate.get_job(job_id)
    if job is None:
        return jsonify(error="No such simulation"), 404
    return jsonify(job.to_dict())


@app.post("/simulate/<job_id>/cancel")
def cancel_simulation(job_id):
    job = simulate.get_job(job_id)
    if job is None:
        return jsonify(error="No such simulation"), 404
    job.cancel()
    return jsonify(job.to_dict())


if __name__ == "__main__":
    load_model()  # fail fast if models/best.pt is missing; warm up for the first move
    app.run(host="127.0.0.1", port=5000, threaded=True)
