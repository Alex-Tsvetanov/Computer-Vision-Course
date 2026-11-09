"""Draw on the camera frame through the inverse homography (lecture 8).

A straight line on the board plane stays straight under a homography, so arrows only need
their two end points mapped back.
"""
import chess
import cv2 as cv
import numpy as np

from .geometry import board_points_to_image
from .moves import square_to_rc


def square_center(square):
    r, c = square_to_rc(square)
    return (c + 0.5, r + 0.5)


def draw_grid(frame, H, color=(0, 255, 0)):
    for i in range(9):
        for a, b in (((i, 0), (i, 8)), ((0, i), (8, i))):
            p = board_points_to_image([a, b], H).astype(int)
            cv.line(frame, tuple(p[0]), tuple(p[1]), color, 1, cv.LINE_AA)
    a8, a1 = board_points_to_image([(0.5, 0.5), (0.5, 7.5)], H).astype(int)
    cv.putText(frame, "a8", tuple(a8), cv.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv.LINE_AA)
    cv.putText(frame, "a1", tuple(a1), cv.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv.LINE_AA)


def fill_square(frame, H, square, color, alpha=0.35):
    r, c = square_to_rc(square)
    poly = board_points_to_image([(c, r), (c + 1, r), (c + 1, r + 1), (c, r + 1)], H).astype(np.int32)
    layer = frame.copy()
    cv.fillConvexPoly(layer, poly, color, cv.LINE_AA)
    cv.addWeighted(layer, alpha, frame, 1 - alpha, 0, dst=frame)


def draw_move_arrow(frame, H, move, color=(0, 140, 255), thickness=6):
    p = board_points_to_image([square_center(move.from_square), square_center(move.to_square)], H).astype(int)
    cv.circle(frame, tuple(p[0]), thickness + 4, color, -1, cv.LINE_AA)
    cv.arrowedLine(frame, tuple(p[0]), tuple(p[1]), color, thickness, cv.LINE_AA, tipLength=0.25)


def draw_occupancy(frame, H, observed, color=(255, 0, 255)):
    for r in range(8):
        for c in range(8):
            if observed[r, c]:
                p = board_points_to_image([(c + 0.5, r + 0.5)], H)[0].astype(int)
                cv.circle(frame, tuple(p), 4, color, -1, cv.LINE_AA)


def draw_hud(frame, lines):
    y = 24
    for text in lines:
        cv.putText(frame, text, (10, y), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv.LINE_AA)
        cv.putText(frame, text, (10, y), cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv.LINE_AA)
        y += 24


def move_list(board, last_n=6):
    sans = []
    tmp = board.root()
    for m in board.move_stack:
        sans.append(tmp.san(m))
        tmp.push(m)
    return " ".join(sans[-last_n:])
