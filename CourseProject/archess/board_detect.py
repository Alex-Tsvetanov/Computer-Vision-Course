"""Find the chessboard in a camera frame (lectures 2, 3, 6, 8).

Pipeline:
  1. CLAHE + Gaussian blur                      - normalise lighting, suppress noise
  2. Canny (thresholds from the median)        - edge map
  3. Standard Hough transform                  - straight lines (rho, theta)
  4. Split lines into two direction families   - k-means on (cos 2θ, sin 2θ), so θ and θ+π agree
  5. Merge near-duplicate lines in each family
  6. Lattice search: try every pair of lines from family A x every pair from family B as the
     board border. Map the quad to an 8x8 square with a homography and count how many of all
     A x B intersections land on integer lattice points. The real border wins because only it
     puts the 9x9 grid intersections on integers.
  7. Refine the homography with every inlier (findHomography, least squares).
  8. Put the corners in a canonical order: board (0,0) is the corner nearest the image top-left
     and the board is not mirrored. Which corner is a8 is decided later (orientation.py).
"""
from dataclasses import dataclass, field
from itertools import combinations

import cv2 as cv
import numpy as np

BOARD_CORNERS = np.float64([[0, 0], [8, 0], [8, 8], [0, 8]])


@dataclass
class BoardDetection:
    H: np.ndarray                 # image -> board units (8x8)
    corners: np.ndarray           # image positions of board (0,0), (8,0), (8,8), (0,8)
    inliers: int                  # lattice points supporting H (max 81)
    debug: dict = field(default_factory=dict)


def preprocess(frame):
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    gray = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    return cv.GaussianBlur(gray, (5, 5), 0)


def auto_canny(gray, lo=40, hi=120):
    """Fixed hysteresis thresholds: a median-based rule misses low-contrast board/frame edges."""
    return cv.Canny(gray, lo, hi)


def hough_lines(edges, max_lines=120):
    """Hough lines with the vote threshold raised until there are at most max_lines."""
    h, w = edges.shape
    threshold = int(0.12 * min(h, w))
    lines = None
    for _ in range(12):
        lines = cv.HoughLines(edges, 1, np.pi / 180, threshold)
        if lines is None or len(lines) <= max_lines:
            break
        threshold = int(threshold * 1.25)
    if lines is None:
        return np.empty((0, 2))
    # OpenCV form: theta in [0, pi), rho may be negative
    return lines[:, 0, :].astype(np.float64)


def split_families(lines):
    """Two direction clusters. Returns (family_a, family_b) or None."""
    if len(lines) < 4:
        return None
    feats = np.float32(np.c_[np.cos(2 * lines[:, 1]), np.sin(2 * lines[:, 1])])
    crit = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 50, 1e-3)
    _, labels, _ = cv.kmeans(feats, 2, None, crit, 5, cv.KMEANS_PP_CENTERS)
    labels = labels.ravel()
    return lines[labels == 0], lines[labels == 1]


def _offset_from_center(lines, center):
    """Signed distance of each line from the image centre, measured along the family mean normal."""
    mean_theta = 0.5 * np.arctan2(np.sin(2 * lines[:, 1]).mean(), np.cos(2 * lines[:, 1]).mean())
    n = np.array([np.cos(mean_theta), np.sin(mean_theta)])
    # Intersect each line with the ray centre + t*n: n_line . (c + t n) = rho
    nl = np.c_[np.cos(lines[:, 1]), np.sin(lines[:, 1])]
    denom = nl @ n
    denom[np.abs(denom) < 1e-6] = 1e-6
    return (lines[:, 0] - nl @ center) / denom


def merge_family(lines, center, tol, max_keep=24):
    """Sort a family across the board and merge lines closer than tol pixels."""
    if len(lines) == 0:
        return lines
    t = _offset_from_center(lines, center)
    order = np.argsort(t)
    lines, t = lines[order], t[order]
    groups, cur = [], [0]
    for i in range(1, len(lines)):
        if t[i] - t[cur[-1]] < tol:
            cur.append(i)
        else:
            groups.append(cur)
            cur = [i]
    groups.append(cur)
    merged = []
    for g in groups:
        # Express every line relative to the first one, so theta ~ 179 deg and ~ 1 deg average properly:
        # (rho, theta) and (-rho, theta - pi) are the same line
        rho, theta = lines[g, 0].copy(), lines[g, 1].copy()
        flip = np.abs(theta - theta[0]) > np.pi / 2
        rho[flip] *= -1
        theta[flip] += np.where(theta[flip] > theta[0], -np.pi, np.pi)
        merged.append((rho.mean(), theta.mean()))
    merged = np.array(merged)
    if len(merged) > max_keep:
        # Too many: keep evenly spread ones (the outer ones are the most important)
        idx = np.round(np.linspace(0, len(merged) - 1, max_keep)).astype(int)
        merged = merged[idx]
    return merged


def intersections(fam_a, fam_b):
    """Array [len(a), len(b), 2] of line intersections (nan where parallel)."""
    out = np.full((len(fam_a), len(fam_b), 2), np.nan)
    for i, (r1, t1) in enumerate(fam_a):
        for j, (r2, t2) in enumerate(fam_b):
            A = np.array([[np.cos(t1), np.sin(t1)], [np.cos(t2), np.sin(t2)]])
            if abs(np.linalg.det(A)) < 1e-6:
                continue
            out[i, j] = np.linalg.solve(A, [r1, r2])
    return out


def _batched_homographies(quads):
    """quads: [N, 4, 2] (already normalised) -> H [N, 3, 3] mapping each quad onto BOARD_CORNERS (DLT)."""
    N = len(quads)
    A = np.zeros((N, 8, 8))
    b = np.zeros((N, 8))
    for p in range(4):
        x, y = quads[:, p, 0], quads[:, p, 1]
        u, v = BOARD_CORNERS[p]
        A[:, 2 * p] = np.stack([x, y, np.ones(N), 0 * x, 0 * x, 0 * x, -u * x, -u * y], axis=1)
        A[:, 2 * p + 1] = np.stack([0 * x, 0 * x, 0 * x, x, y, np.ones(N), -v * x, -v * y], axis=1)
        b[:, 2 * p], b[:, 2 * p + 1] = u, v
    h = np.linalg.solve(A, b[..., None])[..., 0]
    return np.concatenate([h, np.ones((N, 1))], axis=1).reshape(N, 3, 3)


def lattice_search(pts, tol=0.15, chunk=4096):
    """Best border quad, tried for every pair of A lines x every pair of B lines (vectorised).

    pts: [nA, nB, 2] intersections. Returns ((H, inlier_mask, score, mapped) or None, valid_mask).
    """
    nA, nB, _ = pts.shape
    flat = pts.reshape(-1, 2)
    valid = ~np.isnan(flat).any(axis=1)
    # Normalise coordinates for a well-conditioned DLT
    c = np.nanmean(flat, axis=0)
    s = np.nanstd(flat) + 1e-9
    N = np.array([[1 / s, 0, -c[0] / s], [0, 1 / s, -c[1] / s], [0, 0, 1]])
    pn = (pts - c) / s
    P = np.c_[(flat[valid] - c) / s, np.ones(valid.sum())].T            # [3, M]

    pa, pb = np.array(list(combinations(range(nA), 2))), np.array(list(combinations(range(nB), 2)))
    I, J = np.repeat(pa[:, 0], len(pb)), np.repeat(pa[:, 1], len(pb))
    K, L = np.tile(pb[:, 0], len(pa)), np.tile(pb[:, 1], len(pa))
    quads = np.stack([pn[I, K], pn[I, L], pn[J, L], pn[J, K]], axis=1)  # [Q, 4, 2]
    ok = ~np.isnan(quads).any(axis=(1, 2))
    x, y = quads[..., 0], quads[..., 1]
    area = 0.5 * np.abs(np.sum(x * np.roll(y, -1, 1) - np.roll(x, -1, 1) * y, axis=1)) * s * s
    ok &= area > 1000
    quads = quads[ok]

    best = None
    for start in range(0, len(quads), chunk):
        q = quads[start:start + chunk]
        try:
            Hs = _batched_homographies(q)
        except np.linalg.LinAlgError:
            continue
        m = Hs @ P                                                     # [C, 3, M]
        mapped = m[:, :2] / m[:, 2:3]
        inside = np.all((mapped > -0.3) & (mapped < 8.3), axis=1)
        near = np.all(np.abs(mapped - np.round(mapped)) < tol, axis=1)
        scores = (inside & near).sum(axis=1)
        i = int(np.argmax(scores))
        if best is None or scores[i] > best[2]:
            H = Hs[i] @ N
            best = (H / H[2, 2], (inside & near)[i], int(scores[i]), mapped[i].T)
    return best, valid


def canonicalize(H):
    """Un-mirror and rotate H (in board space) so board (0,0) is nearest the image top-left."""
    corners = cv.perspectiveTransform(BOARD_CORNERS.reshape(-1, 1, 2), np.linalg.inv(H)).reshape(-1, 2)
    x, y = corners[:, 0], corners[:, 1]
    signed_area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    if signed_area < 0:            # mirrored: flip board x
        H = np.array([[-1, 0, 8], [0, 1, 0], [0, 0, 1]], dtype=np.float64) @ H
    for _ in range(4):
        corners = cv.perspectiveTransform(BOARD_CORNERS.reshape(-1, 1, 2), np.linalg.inv(H)).reshape(-1, 2)
        if np.argmin(corners.sum(axis=1)) == 0:
            break
        H = ROT90 @ H
    return H, corners


# Rotate board space by 90 degrees about its centre: (x, y) -> (y, 8 - x)
ROT90 = np.array([[0, 1, 0], [-1, 0, 8], [0, 0, 1]], dtype=np.float64)


def homography_from_corners(corners):
    """H from four clicked image corners in the order TL, TR, BR, BL (manual fallback)."""
    H = cv.getPerspectiveTransform(np.float32(corners), np.float32(BOARD_CORNERS))
    return canonicalize(H)[0]


def detect_board(frame, min_inliers=40):
    """Find the board. Returns a BoardDetection or None."""
    gray = preprocess(frame)
    edges = auto_canny(gray)
    lines = hough_lines(edges)
    debug = {"edges": edges, "lines": lines}
    fams = split_families(lines)
    if fams is None:
        return None
    h, w = gray.shape
    center = np.array([w / 2, h / 2])
    tol = min(h, w) / 60
    fam_a = merge_family(fams[0], center, tol)
    fam_b = merge_family(fams[1], center, tol)
    debug.update(fam_a=fam_a, fam_b=fam_b)
    if len(fam_a) < 2 or len(fam_b) < 2:
        return None
    pts = intersections(fam_a, fam_b)
    best, valid = lattice_search(pts)
    if best is None or best[2] < min_inliers:
        return None
    H0, mask, score, mapped = best
    img_pts = pts.reshape(-1, 2)[valid][mask]
    board_pts = np.round(mapped[mask])
    H, _ = cv.findHomography(img_pts, board_pts, 0)
    if H is None:
        H = H0
    H, corners = canonicalize(H)
    return BoardDetection(H=H, corners=corners, inliers=score, debug=debug)


def draw_lines(frame, lines, color):
    out = frame
    for rho, theta in lines:
        a, b = np.cos(theta), np.sin(theta)
        x0, y0 = a * rho, b * rho
        p1 = (int(x0 + 3000 * -b), int(y0 + 3000 * a))
        p2 = (int(x0 - 3000 * -b), int(y0 - 3000 * a))
        cv.line(out, p1, p2, color, 1, cv.LINE_AA)
    return out
