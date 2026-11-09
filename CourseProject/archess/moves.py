"""Turn occupancy changes into legal chess moves (lecture 4: region / change detection).

Only occupancy (empty / occupied) is observed, not piece identity. That is enough when the game
starts from a known position: every legal move predicts a new occupancy grid, and the observed
grid picks the move. Castling, en passant and promotion fall out for free.

Captures can be ambiguous (Qd1xd7 and Qd1xg4 both just empty d1). Ties are broken by how much the
destination square's appearance changed between the last stable frame and the current one.
"""
import chess
import cv2 as cv
import numpy as np

from .geometry import square_crop


def square_to_rc(square):
    """chess square -> (row, col) in the standard warped orientation."""
    return 7 - chess.square_rank(square), chess.square_file(square)


def occupancy_of(board):
    occ = np.zeros((8, 8), bool)
    for sq in board.piece_map():
        r, c = square_to_rc(sq)
        occ[r, c] = True
    return occ


def square_change(prev_warp, cur_warp, square):
    r, c = square_to_rc(square)
    a = cv.cvtColor(square_crop(prev_warp, r, c, 0.15), cv.COLOR_BGR2GRAY).astype(np.float32)
    b = cv.cvtColor(square_crop(cur_warp, r, c, 0.15), cv.COLOR_BGR2GRAY).astype(np.float32)
    return float(np.abs(a - b).mean())


def candidate_moves(board):
    """Legal moves, with under-promotions dropped (assume queen; can't see the piece)."""
    for m in board.legal_moves:
        if m.promotion and m.promotion != chess.QUEEN:
            continue
        yield m


def infer_move(board, observed, prev_warp=None, cur_warp=None, tolerance=0):
    """Return (move or None, ranked list of (mismatches, -change, move))."""
    ranked = []
    for m in candidate_moves(board):
        b = board.copy(stack=False)
        b.push(m)
        mismatch = int((occupancy_of(b) != observed).sum())
        if mismatch <= tolerance:
            change = square_change(prev_warp, cur_warp, m.to_square) if prev_warp is not None else 0.0
            ranked.append((mismatch, -change, m))
    ranked.sort(key=lambda t: (t[0], t[1]))
    return (ranked[0][2] if ranked else None), ranked
