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

from engine import get_ai_move, load_model, top_moves  # noqa: E402

app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="/static")


def _result(board):
    """'1-0' / '0-1' / '1/2-1/2' if the game is over, else None."""
    if board.is_game_over(claim_draw=True):
        return board.result(claim_draw=True)
    return None


@app.get("/")
def index():
    return send_from_directory(STATIC_DIR, "index.html")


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

    temperature = data.get("temperature", 0.0)
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        return jsonify(error="'temperature' must be a number"), 400
    temperature = min(max(float(temperature), 0.0), 1.0)

    if board.is_game_over(claim_draw=True):
        return jsonify(move=None, fen=board.fen(), top_moves=[],
                       game_over=True, result=_result(board))

    tops = []
    for uci, prob in top_moves(board, 3):
        tops.append({"uci": uci, "san": board.san(chess.Move.from_uci(uci)), "prob": prob})

    ai_move = get_ai_move(board, temperature=temperature)
    board.push(ai_move)
    result = _result(board)
    return jsonify(move=ai_move.uci(), fen=board.fen(), top_moves=tops,
                   game_over=result is not None, result=result)


if __name__ == "__main__":
    load_model()  # fail fast if models/best.pt is missing; warm up for the first move
    app.run(host="127.0.0.1", port=5000)
