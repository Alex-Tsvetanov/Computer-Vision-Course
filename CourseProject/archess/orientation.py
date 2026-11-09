"""Decide which corner of the detected board is a8 (lectures 4, 7).

After board_detect, the warped board can be any of 4 rotations of the real one. The standard
orientation used everywhere downstream is: warped row 0 = rank 8, column 0 = file a
(white plays from the bottom of the warped image).

At the starting position this is decided from the image alone:
  * occupancy pattern - the four occupied ranks are rows, not columns;
  * piece brightness  - white pieces (ranks 1-2) are brighter than black ones (ranks 7-8);
  * square parity     - a1 (bottom-left) is a dark square.
"""
import cv2 as cv
import numpy as np

from .board_detect import ROT90
from .geometry import square_crop, warp_board


def _row_means(gray, rows):
    return np.mean([square_crop(gray, r, c, 0.3).mean() for r in rows for c in range(8)])


def _orientation_score(gray, texture):
    """Higher = more likely the standard orientation. gray/texture are 8x8-square images."""
    tex = np.array([[square_crop(texture, r, c, 0.2).mean() for c in range(8)] for r in range(8)])
    occ_score = tex[[0, 1, 6, 7], :].mean() - tex[2:6, :].mean()
    color_score = _row_means(gray, [6, 7]) - _row_means(gray, [0, 1])
    light = [square_crop(gray, r, c, 0.2).mean() for r in range(2, 6) for c in range(8) if (r + c) % 2 == 0]
    dark = [square_crop(gray, r, c, 0.2).mean() for r in range(2, 6) for c in range(8) if (r + c) % 2 == 1]
    parity_score = np.mean(light) - np.mean(dark)
    return occ_score + 0.5 * np.sign(color_score) * min(abs(color_score), 50) + 0.25 * parity_score


def auto_orient(frame, H):
    """Return H rotated (in board space) so the warp is in the standard orientation."""
    best_H, best_score = H, -np.inf
    Hk = H
    for _ in range(4):
        warped = warp_board(frame, Hk)
        gray = cv.cvtColor(warped, cv.COLOR_BGR2GRAY)
        texture = cv.morphologyEx(gray, cv.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        s = _orientation_score(gray.astype(np.float32), texture.astype(np.float32))
        if s > best_score:
            best_H, best_score = Hk, s
        Hk = ROT90 @ Hk
    return best_H


def rotate(H):
    """Manual override: rotate the board mapping by 90 degrees."""
    return ROT90 @ H

