"""Phase 2 + 3: turn chess moves and positions into numbers for the neural network.

Moves  -> an integer from 0 to 4671 (AlphaZero-style: 64 from-squares x 73 move types)
Boards -> a (14, 8, 8) array of 0s and 1s (896 numbers once flattened)

Everything is encoded from the point of view of the side to move: when it's
Black's turn the board is mirrored, so the model always "plays as White".

Run this file directly to self-test:  python3 src/encoding.py
"""
import chess
import numpy as np

NUM_MOVES = 64 * 73  # 4672
BOARD_SHAPE = (14, 8, 8)

# 8 queen directions as (file change, rank change): N, NE, E, SE, S, SW, W, NW
QUEEN_DIRECTIONS = [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)]
KNIGHT_MOVES = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)]
UNDERPROMOTIONS = [chess.KNIGHT, chess.BISHOP, chess.ROOK]

# move "types" 0-55 are queen-style, 56-63 knight, 64-72 underpromotions
KNIGHT_OFFSET = 56
UNDERPROMO_OFFSET = 64


def _mirror_move(move):
    """Flip a move vertically (rank 1 <-> rank 8)."""
    return chess.Move(chess.square_mirror(move.from_square),
                      chess.square_mirror(move.to_square),
                      promotion=move.promotion)


# ---------------------------------------------------------------- moves

def encode_move(board, move):
    """Return the integer index (0-4671) of `move` in position `board`."""
    if board.turn == chess.BLACK:
        move = _mirror_move(move)

    from_sq = move.from_square
    dx = chess.square_file(move.to_square) - chess.square_file(from_sq)
    dy = chess.square_rank(move.to_square) - chess.square_rank(from_sq)

    if move.promotion is not None and move.promotion != chess.QUEEN:
        # underpromotion: direction (-1, 0, +1) x piece (N, B, R)
        move_type = UNDERPROMO_OFFSET + (dx + 1) * 3 + UNDERPROMOTIONS.index(move.promotion)
    elif (dx, dy) in KNIGHT_MOVES:
        move_type = KNIGHT_OFFSET + KNIGHT_MOVES.index((dx, dy))
    else:
        distance = max(abs(dx), abs(dy))
        direction = (dx // distance, dy // distance)  # unit step, e.g. (1, -1)
        move_type = QUEEN_DIRECTIONS.index(direction) * 7 + (distance - 1)

    return from_sq * 73 + move_type


def decode_move(index, board):
    """Turn an index back into a chess.Move for `board`. Returns None if the
    index points off the board. (It may still be illegal - check with
    `move in board.legal_moves`.)"""
    from_sq, move_type = divmod(int(index), 73)
    from_file, from_rank = chess.square_file(from_sq), chess.square_rank(from_sq)
    promotion = None

    if move_type < KNIGHT_OFFSET:
        direction, distance = divmod(move_type, 7)
        dx, dy = QUEEN_DIRECTIONS[direction]
        dx, dy = dx * (distance + 1), dy * (distance + 1)
    elif move_type < UNDERPROMO_OFFSET:
        dx, dy = KNIGHT_MOVES[move_type - KNIGHT_OFFSET]
    else:
        d, piece = divmod(move_type - UNDERPROMO_OFFSET, 3)
        dx, dy = d - 1, 1
        promotion = UNDERPROMOTIONS[piece]

    to_file, to_rank = from_file + dx, from_rank + dy
    if not (0 <= to_file < 8 and 0 <= to_rank < 8):
        return None
    to_sq = chess.square(to_file, to_rank)

    # a pawn reaching the last rank with a queen-style move promotes to a queen
    real_from = chess.square_mirror(from_sq) if board.turn == chess.BLACK else from_sq
    if (promotion is None and to_rank == 7
            and board.piece_type_at(real_from) == chess.PAWN):
        promotion = chess.QUEEN

    move = chess.Move(from_sq, to_sq, promotion=promotion)
    if board.turn == chess.BLACK:
        move = _mirror_move(move)
    return move


def legal_move_mask(board):
    """A boolean array of length 4672, True for every legal move's index."""
    mask = np.zeros(NUM_MOVES, dtype=bool)
    for move in board.legal_moves:
        mask[encode_move(board, move)] = True
    return mask


# ---------------------------------------------------------------- boards

def encode_board(board):
    """Return a (14, 8, 8) uint8 array.

    Planes 0-5:  side to move's  P, N, B, R, Q, K
    Planes 6-11: opponent's      P, N, B, R, Q, K
    Plane 12:    all 1s if this position has occurred before
    Plane 13:    all 1s if it has occurred twice before
    """
    planes = np.zeros(BOARD_SHAPE, dtype=np.uint8)
    me = board.turn

    for square, piece in board.piece_map().items():
        if me == chess.BLACK:
            square = chess.square_mirror(square)
        plane = piece.piece_type - 1          # PAWN=1 ... KING=6  ->  0..5
        if piece.color != me:
            plane += 6
        planes[plane, chess.square_rank(square), chess.square_file(square)] = 1

    # repetition info needs the move history (board built by pushing moves)
    if board.is_repetition(2):
        planes[12] = 1
    if board.is_repetition(3):
        planes[13] = 1
    return planes


# ---------------------------------------------------------------- self-test

if __name__ == "__main__":
    import random

    random.seed(0)
    positions = 0
    promotions = 0
    for game in range(200):
        board = chess.Board()
        while not board.is_game_over() and board.ply() < 200:
            seen = set()
            for move in board.legal_moves:
                if move.promotion:
                    promotions += 1
                idx = encode_move(board, move)
                assert 0 <= idx < NUM_MOVES, (board.fen(), move, idx)
                assert decode_move(idx, board) == move, (board.fen(), move, idx)
                assert idx not in seen, f"two moves share index {idx} in {board.fen()}"
                seen.add(idx)
            positions += 1
            board.push(random.choice(list(board.legal_moves)))

    start = encode_board(chess.Board())
    assert start[:12].sum() == 32 and start[:6].sum() == 16 and start[6:12].sum() == 16
    # after 1.e4 it's Black to move, so Black's pieces should be in planes 0-5
    b = chess.Board(); b.push_uci("e2e4")
    assert encode_board(b)[0, 1].sum() == 8   # Black's pawns, seen from Black's side, on "rank 2"

    print(f"All tests passed ({positions} positions, {promotions} promotion moves checked).")
