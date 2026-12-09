"""Phase 7: load the trained model and use it to choose moves.

    from engine import get_ai_move
    move = get_ai_move(board)            # always a legal chess.Move

Self-test (plays one full game, model vs itself):  python3 src/engine.py
"""
from pathlib import Path

import chess
import numpy as np
import torch

from encoding import decode_move, encode_board, legal_move_mask
from model import build_model

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "lichess_cnn.pt"

_model = None


def load_model(path=MODEL_PATH):
    """Load the model once and reuse it."""
    global _model
    if _model is None:
        if not Path(path).exists():
            raise FileNotFoundError(f"No model at {path}. Run train.py first.")
        checkpoint = torch.load(path, map_location="cpu")
        _model = build_model(**{k: v for k, v in checkpoint.items() if k != "state_dict"})
        _model.load_state_dict(checkpoint["state_dict"])
        _model.eval()
    return _model


def move_probabilities(board):
    """Probability for each of the 4672 move indices, with illegal moves set to 0."""
    model = load_model()
    x = torch.from_numpy(encode_board(board).reshape(1, -1))
    with torch.no_grad():
        logits = model(x)[0].numpy()
    logits[~legal_move_mask(board)] = -np.inf          # the legal move mask
    probs = np.exp(logits - logits.max())
    return probs / probs.sum()


def get_ai_move(board, temperature=0.0):
    """Pick a legal move for the side to move.

    temperature = 0   -> always the model's top move (same game every time)
    temperature > 0   -> sample; higher = more random (try 0.5 to 1.0)
    """
    probs = move_probabilities(board)
    if temperature <= 0:
        index = int(np.argmax(probs))
    else:
        weighted = probs ** (1.0 / temperature)
        index = int(np.random.choice(len(probs), p=weighted / weighted.sum()))
    return decode_move(index, board)


def top_moves(board, n=3):
    """The model's n favourite moves as [(uci, probability), ...]."""
    probs = move_probabilities(board)
    best = np.argsort(probs)[::-1][:n]
    return [(decode_move(i, board).uci(), float(probs[i])) for i in best if probs[i] > 0]


if __name__ == "__main__":
    board = chess.Board()
    print("Model's favourite first moves:", top_moves(board))
    while not board.is_game_over(claim_draw=True) and board.ply() < 300:
        move = get_ai_move(board, temperature=0.5)
        assert move in board.legal_moves, f"illegal move {move}"
        board.push(move)
    print(f"Self-play game finished after {board.ply()} plies: {board.result(claim_draw=True)}")
    print(board)
    print("Engine OK - every move was legal.")
