"""Board coordinates and homography helpers.

Board space is the top-down view: the board is 8x8 units, (0, 0) is the top-left corner of the
warped image and (8, 8) the bottom-right one. Warped images use SQUARE_PX pixels per unit.
Row 0 / column 0 of the warped board is the top-left square; which chess square that is depends
on the orientation (see orientation.py).
"""
import cv2 as cv
import numpy as np

SQUARE_PX = 64
BOARD_PX = 8 * SQUARE_PX


def board_to_warp_matrix():
    """Scale from board units to warped-image pixels."""
    return np.diag([SQUARE_PX, SQUARE_PX, 1.0])


def warp_board(frame, H_img_to_board):
    """Top-down BOARD_PX x BOARD_PX view of the board."""
    M = board_to_warp_matrix() @ H_img_to_board
    return cv.warpPerspective(frame, M, (BOARD_PX, BOARD_PX))


def board_points_to_image(points, H_img_to_board):
    """Map Nx2 board-unit points back into the camera frame."""
    H_inv = np.linalg.inv(H_img_to_board)
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
    return cv.perspectiveTransform(pts, H_inv).reshape(-1, 2)


def image_points_to_board(points, H_img_to_board):
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
    return cv.perspectiveTransform(pts, H_img_to_board).reshape(-1, 2)


def cell_center(row, col):
    return (col + 0.5, row + 0.5)


def square_crop(warped, row, col, margin=0.2):
    """Central part of one square of the warped board (margin = fraction cut on each side)."""
    m = int(SQUARE_PX * margin)
    y0, x0 = row * SQUARE_PX, col * SQUARE_PX
    return warped[y0 + m:y0 + SQUARE_PX - m, x0 + m:x0 + SQUARE_PX - m]
