"""Board detection entry point used by the app and tools.

Primary: dark-square lattice (board_quads.py) - 95.9% on ChessReD2K real photos.
Fallback: Hough lines + lattice search (board_detect.py) - 5.4% on real photos, kept for
comparison in the report and for clean views where it works.
"""
from .board_detect import detect_board as detect_board_hough
from .board_quads import detect_board_quads


def find_board(frame, method="auto"):
    if method == "hough":
        return detect_board_hough(frame)
    det = detect_board_quads(frame)
    if det is None and method == "auto":
        det = detect_board_hough(frame)
    return det
