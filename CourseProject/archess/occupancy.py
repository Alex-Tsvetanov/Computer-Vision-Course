"""Empty vs occupied squares (lectures 5, 7).

Each square's centre gets a texture score:
  * morphological gradient (dilate - erode) mean - piece outlines and shading, independent of
    the square's own flat colour;
  * grey-level standard deviation.
The threshold is learned once from a frame whose occupancy is known (the starting position),
so it adapts to the board, the pieces and the lighting. Before calibration Otsu's method on the
64 scores is used.

Known challenge for the report: tall pieces seen at an angle spill into the square behind them.
A smaller / lower crop or a learned classifier (pieces.py) reduces this.
"""
import cv2 as cv
import numpy as np

from .geometry import square_crop

KERNEL = np.ones((3, 3), np.uint8)


def square_scores(warped, margin=0.22):
    gray = cv.cvtColor(warped, cv.COLOR_BGR2GRAY) if warped.ndim == 3 else warped
    gray = cv.GaussianBlur(gray, (3, 3), 0)
    grad = cv.morphologyEx(gray, cv.MORPH_GRADIENT, KERNEL).astype(np.float32)
    scores = np.zeros((8, 8), np.float32)
    for r in range(8):
        for c in range(8):
            g = square_crop(grad, r, c, margin)
            p = square_crop(gray, r, c, margin).astype(np.float32)
            scores[r, c] = g.mean() + 0.5 * p.std()
    return scores


class OccupancyModel:
    def __init__(self):
        self.threshold = None

    def calibrate(self, warped, occupied):
        """occupied: 8x8 bool array of the known position."""
        s = square_scores(warped)
        occ, emp = s[occupied], s[~occupied]
        if len(occ) == 0 or len(emp) == 0:
            raise ValueError("calibration needs both empty and occupied squares")
        # Midpoint between the closest members of the two groups (robust to one outlier each)
        lo, hi = np.percentile(emp, 95), np.percentile(occ, 5)
        self.threshold = float((lo + hi) / 2) if hi > lo else float((emp.mean() + occ.mean()) / 2)
        return {"threshold": self.threshold, "empty_max": float(emp.max()), "occupied_min": float(occ.min())}

    def predict(self, warped):
        s = square_scores(warped)
        thr = self.threshold
        if thr is None:
            u8 = cv.normalize(s, None, 0, 255, cv.NORM_MINMAX).astype(np.uint8)
            t, _ = cv.threshold(u8, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
            thr = s.min() + (t / 255.0) * (s.max() - s.min())
        return s > thr, s
