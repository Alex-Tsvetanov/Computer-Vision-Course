"""Synthetic camera frames of a board with flat pieces, with known ground truth.

Used by the tests and to try the app without a camera:
    python tools/make_synthetic.py --moves e4 e5 Nf3
"""
import chess
import cv2 as cv
import numpy as np

S = 80                      # pixels per square in the flat render
BORDER = 0.6                # wooden frame around the playing area, in squares
LIGHT, DARK, FRAME = (190, 215, 235), (70, 110, 150), (40, 70, 100)
RADIUS = {chess.PAWN: 0.24, chess.KNIGHT: 0.30, chess.BISHOP: 0.30,
          chess.ROOK: 0.32, chess.QUEEN: 0.36, chess.KING: 0.38}


def render_flat(board):
    """Top-down image; board unit (x, y) is at pixel ((x + BORDER) * S, (y + BORDER) * S)."""
    n = int((8 + 2 * BORDER) * S)
    img = np.full((n, n, 3), FRAME, np.uint8)
    off = int(BORDER * S)
    for r in range(8):
        for c in range(8):
            color = LIGHT if (r + c) % 2 == 0 else DARK
            cv.rectangle(img, (off + c * S, off + r * S), (off + (c + 1) * S - 1, off + (r + 1) * S - 1), color, -1)
    for sq, piece in board.piece_map().items():
        r, c = 7 - chess.square_rank(sq), chess.square_file(sq)
        center = (off + int((c + 0.5) * S), off + int((r + 0.5) * S))
        rad = int(RADIUS[piece.piece_type] * S)
        fill, edge = ((235, 235, 235), (20, 20, 20)) if piece.color else ((25, 25, 25), (220, 220, 220))
        cv.circle(img, center, rad, fill, -1, cv.LINE_AA)
        cv.circle(img, center, rad, edge, 2, cv.LINE_AA)
        cv.putText(img, piece.symbol().upper(), (center[0] - 9, center[1] + 9),
                   cv.FONT_HERSHEY_SIMPLEX, 0.8, edge, 2, cv.LINE_AA)
    return img


def camera_frame(board, rng=None, size=(960, 720), rotation_quarters=0, noise=6.0):
    """Perspective view of the board. Returns (frame, H_true image->board units)."""
    rng = np.random.default_rng(rng)
    flat = render_flat(board)
    flat = np.ascontiguousarray(np.rot90(flat, rotation_quarters))
    n = flat.shape[0]
    w, h = size
    cx, cy, half = w / 2, h / 2, min(w, h) * 0.42
    dst = np.float32([[cx - half * 1.0, cy - half * 0.75], [cx + half * 1.0, cy - half * 0.75],
                      [cx + half * 1.25, cy + half * 0.95], [cx - half * 1.25, cy + half * 0.95]])
    dst += rng.uniform(-0.06, 0.06, dst.shape).astype(np.float32) * half
    src = np.float32([[0, 0], [n, 0], [n, n], [0, n]])
    M = cv.getPerspectiveTransform(src, dst)              # flat pixels -> image
    bg = np.full((h, w, 3), 120, np.uint8)
    bg = cv.add(bg, rng.normal(0, 20, (h, w, 3)).clip(-60, 60).astype(np.int16).astype(np.uint8), dtype=cv.CV_8U)
    bg = cv.GaussianBlur(bg, (21, 21), 0)
    frame = cv.warpPerspective(flat, M, (w, h), dst=bg, borderMode=cv.BORDER_TRANSPARENT)
    frame = np.clip(frame + rng.normal(0, noise, frame.shape), 0, 255).astype(np.uint8)
    # board units -> flat pixels (before the rot90 above, which we undo in board space)
    k = rotation_quarters % 4
    B = np.diag([S, S, 1.0])
    B[:2, 2] = BORDER * S
    R = np.eye(3)
    for _ in range(k):   # np.rot90 (counter-clockwise) on an n x n image: (x, y) -> (y, n - x)
        R = np.array([[0, 1, 0], [-1, 0, n], [0, 0, 1]]) @ R
    H_board_to_img = M @ R @ B
    return frame, np.linalg.inv(H_board_to_img)
