"""Find the chessboard from its dark squares (lectures 4, 5, 8) - robust on real photos.

Why not lines: on a wooden table, wood grain and other straight structures win the Hough vote
and the board's own grid lines are lost (see the README benchmark). Squares are distinctive:
wood grain never forms small dark quadrilaterals.

Pipeline:
  1. Adaptive threshold (dark = 1), block size relative to the image (larger than a square)
  2. Erosion at three strengths - dark squares touch at their corners, and on wooden boards the
     edge squares touch the dark frame; stronger erosion separates them, lighter keeps small squares
  3. Contours (RETR_CCOMP, so squares inside a closed dark frame are found too) -> convex hull ->
     approxPolyDP: keep convex quads of plausible size = cell candidates
  4. Lattice growing, from every candidate as a seed:
       seed quad -> unit cell (homography); map all quad centres; dark cells must land on
       (i + 0.5, j + 0.5) with i + j even (checkerboard parity). Refit on the inliers with a
       growing radius (1.5, 3, 5, all) so the model extends gradually through perspective.
     The seed with the most inliers wins (carpet tiles or stray blobs form their own, smaller lattice).
  5. Board window: among 8x8 windows holding (nearly) the most squares, pick the one whose cells
     alternate dark/light with their neighbours. Board cells alternate; the margin around the
     board does not, whatever its colour (white paper or dark wood).
  6. Refinement: re-match every quad (centre + corners) to the 32 dark cells and refit (RANSAC),
     then snap the 49 inner X-corners with cornerSubPix, keep real saddle points, refit again.

ChessReD2K (2,078 real photos): 97.9% within 0.25 squares, median error 0.06 squares, ~80 ms at 1024 px.
"""
import cv2 as cv
import numpy as np

from .board_detect import BoardDetection, canonicalize

UNIT = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])


def dark_square_quads(gray):
    h, w = gray.shape
    s = min(h, w)
    block = int(s / 10) | 1
    thresholded = cv.adaptiveThreshold(gray, 255, cv.ADAPTIVE_THRESH_MEAN_C, cv.THRESH_BINARY_INV, block, 15)
    min_area, max_area = (s / 200) ** 2, (s / 6) ** 2
    base = max(1, int(round(s / 500)))
    quads, centers, binary = [], [], None
    # Several erosion strengths: light erosion keeps small squares, strong erosion splits squares
    # that touch each other at the corners or touch a dark board frame.
    for erode_px in (base, 2 * base, 4 * base):
        binary = cv.erode(thresholded, np.ones((3, 3), np.uint8), iterations=erode_px)
        # RETR_CCOMP, not RETR_EXTERNAL: with a dark board frame (a closed ring) every square lies
        # inside the frame's hole, and RETR_EXTERNAL would return only the frame.
        contours, hierarchy = cv.findContours(binary, cv.RETR_CCOMP, cv.CHAIN_APPROX_SIMPLE)
        if hierarchy is None:
            continue
        outer = [c for c, hrow in zip(contours, hierarchy[0]) if hrow[3] == -1]
        for c in outer:
            area = cv.contourArea(c)
            if not (min_area < area < max_area):
                continue
            hull = cv.convexHull(c)
            approx = cv.approxPolyDP(hull, 0.08 * cv.arcLength(hull, True), True)
            if len(approx) != 4 or area / max(cv.contourArea(approx), 1) < 0.8:
                continue
            q = approx.reshape(4, 2).astype(np.float64)
            center = q.mean(axis=0)
            side = np.sqrt(cv.contourArea(approx))
            if any(np.linalg.norm(center - c0) < side / 3 for c0 in centers):
                continue                     # already found at a lighter erosion
            # Undo the erosion so the quad approximates the full square
            quads.append(center + (q - center) * (1 + 2 * erode_px / max(side, 1)))
            centers.append(center)
    return quads, binary


def _map(H, pts):
    p = np.c_[pts, np.ones(len(pts))] @ H.T
    return p[:, :2] / p[:, 2:3]


def _lattice_inliers(H, centers, tol, radius):
    u = _map(H, centers) - 0.5
    cell = np.round(u)
    err = np.abs(u - cell).max(axis=1)
    mask = (err < tol) & ((cell.sum(axis=1) % 2) == 0) & (np.abs(cell).max(axis=1) <= radius)
    # One quad per cell: keep the best-fitting one (a degenerate H maps many quads into one cell)
    best = {}
    for k in np.flatnonzero(mask):
        key = (int(cell[k, 0]), int(cell[k, 1]))
        if key not in best or err[k] < err[best[key]]:
            best[key] = k
    unique = np.zeros(len(centers), bool)
    unique[list(best.values())] = True
    return unique, cell.astype(int)


def _plausible(H, seed_quad):
    """The refit must still map the seed quad onto (about) the unit cell."""
    return np.abs(_map(H, seed_quad) - UNIT).max() < 0.35


def grow_lattice(quads, seed, tol=0.25):
    centers = np.array([q.mean(axis=0) for q in quads])
    H = cv.getPerspectiveTransform(np.float32(quads[seed]), UNIT).astype(np.float64)
    for radius in (1.5, 3, 5, 99):
        mask, cells = _lattice_inliers(H, centers, tol, radius)
        if mask.sum() >= 4:
            src = np.vstack([centers[mask], quads[seed]])
            dst = np.vstack([cells[mask] + 0.5, UNIT])
            H2, _ = cv.findHomography(src, dst, 0)
            if H2 is not None and _plausible(H2, quads[seed]):
                H = H2
    mask, cells = _lattice_inliers(H, centers, tol, 99)
    return H, mask, cells


def _cell_brightness(gray, H, i0, i1, j0, j1):
    """Median grey level of the central part of each lattice cell in [i0, i1] x [j0, j1]."""
    H_inv = np.linalg.inv(H)
    h, w = gray.shape
    out = {}
    for i in range(i0, i1 + 1):
        for j in range(j0, j1 + 1):
            pts = _map(H_inv, np.array([[i + a, j + b] for a in (0.3, 0.5, 0.7) for b in (0.3, 0.5, 0.7)]))
            x, y = pts[:, 0].astype(int), pts[:, 1].astype(int)
            if np.all((x >= 0) & (x < w) & (y >= 0) & (y < h)):
                out[(i, j)] = float(np.median(gray[y, x]))
    return out


def choose_window(gray, H, cells):
    """Top-left lattice cell (ox, oy) of the 8x8 board that best explains the dark cells."""
    i_min, j_min = cells.min(axis=0)
    i_max, j_max = cells.max(axis=0)
    # Stray blobs can land on far lattice points: keep the windows holding the most squares
    counts = {}
    for ox in range(i_min - 7, i_max + 1):
        for oy in range(j_min - 7, j_max + 1):
            inside = (cells[:, 0] >= ox) & (cells[:, 0] < ox + 8) & (cells[:, 1] >= oy) & (cells[:, 1] < oy + 8)
            counts[(ox, oy)] = int(inside.sum())
    top = max(counts.values())
    # Not only the max: dark pieces on the margin can make a shifted window win the count
    candidates = [k for k, v in counts.items() if v >= top - 4]
    if len(candidates) == 1:
        return candidates[0]
    xs = [c[0] for c in candidates]
    ys = [c[1] for c in candidates]
    i0, j0 = min(xs), min(ys)
    bright = _cell_brightness(gray, H, i0, max(xs) + 7, j0, max(ys) + 7)
    if len(bright) < 16:
        return None
    B = np.full((max(xs) + 8 - i0, max(ys) + 8 - j0), np.nan)
    for (i, j), v in bright.items():
        B[i - i0, j - j0] = v
    norm = max(np.nanpercentile(B, 80) - np.nanpercentile(B, 20), 1.0)
    best, best_score = None, -np.inf
    for ox, oy in candidates:
        W = B[ox - i0:ox - i0 + 8, oy - j0:oy - j0 + 8]
        # Alternation: each cell vs. the mean of its in-window 4-neighbours. Dark-parity cells
        # (i + j even, like the detected quads) should be darker than their neighbours, the others
        # lighter. Board cells alternate; a margin or frame (white or dark wood) does not.
        P = np.pad(W, 1, constant_values=np.nan)
        neigh = np.nanmean(np.stack([P[:-2, 1:-1], P[2:, 1:-1], P[1:-1, :-2], P[1:-1, 2:]]), axis=0)
        ii, jj = np.meshgrid(np.arange(8) + ox, np.arange(8) + oy, indexing="ij")
        sign = np.where((ii + jj) % 2 == 0, 1.0, -1.0)
        alternation = np.nansum(np.clip(sign * (neigh - W) / norm, -1, 1))
        score = alternation + 1.0 * counts[(ox, oy)]
        if score > best_score:
            best, best_score = (ox, oy), score
    return best


def _is_saddle(gray, p, r):
    """Opposite quadrants alike, adjacent ones different: an X-corner between four squares."""
    x, y = int(round(p[0])), int(round(p[1]))
    h, w = gray.shape
    if x - r < 0 or y - r < 0 or x + r >= w or y + r >= h:
        return False
    q = [gray[y - r:y, x - r:x].mean(), gray[y - r:y, x:x + r].mean(),
         gray[y:y + r, x:x + r].mean(), gray[y:y + r, x - r:x].mean()]
    diag = abs(q[0] - q[2]) + abs(q[1] - q[3])
    adj = abs((q[0] + q[2]) - (q[1] + q[3])) / 2
    return adj > 25 and diag < adj


def refine_with_xcorners(gray, H):
    """Snap the 49 predicted inner corners to the image and refit (RANSAC). Returns (H, n_used)."""
    grid = np.array([[c, r] for r in range(1, 8) for c in range(1, 8)], np.float64)
    pred = _map(np.linalg.inv(H), grid)
    sq = np.sqrt(abs(cv.contourArea(np.float32(_map(np.linalg.inv(H), UNIT * 8))))) / 8
    win = max(2, int(sq / 4))
    h, w = gray.shape
    inside = (pred[:, 0] > win + 1) & (pred[:, 0] < w - win - 2) & (pred[:, 1] > win + 1) & (pred[:, 1] < h - win - 2)
    grid, pred = grid[inside], pred[inside]
    if len(pred) < 12:
        return H, 0
    pts = np.float32(pred).reshape(-1, 1, 2).copy()
    crit = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    cv.cornerSubPix(gray, pts, (win, win), (-1, -1), crit)
    pts = pts.reshape(-1, 2).astype(np.float64)
    moved = np.linalg.norm(pts - pred, axis=1)
    keep = (moved < sq * 0.25) & np.array([_is_saddle(gray, p, max(2, int(sq / 3))) for p in pts])
    if keep.sum() < 12:
        return H, int(keep.sum())
    H2, inl = cv.findHomography(pts[keep], grid[keep], cv.RANSAC, sq * 0.08)
    if H2 is None:
        return H, 0
    return H2, int(inl.sum())


def refit_on_board(quads, H, tol=0.3):
    """Re-associate every quad with the 32 dark cells of the chosen board and refit, using centres
    and corners. Corners carry the perspective far better than centres alone."""
    src, dst = [], []
    for q in quads:
        c = _map(H, q.mean(axis=0)[None])[0] - 0.5
        cell = np.round(c)
        if np.abs(c - cell).max() > tol or not (0 <= cell[0] < 8 and 0 <= cell[1] < 8):
            continue
        corners = _map(H, q)
        snapped = np.round(corners)
        if np.abs(corners - snapped).max() > tol:
            continue
        src += [q.mean(axis=0), *q]
        dst += [cell + 0.5, *snapped]
    if len(src) < 12:
        return H
    H2, _ = cv.findHomography(np.array(src), np.array(dst), cv.RANSAC, 0.15)
    return H2 if H2 is not None else H


def detect_board_quads(frame, min_inliers=6, refine=True):
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    gray = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    quads, binary = dark_square_quads(gray)
    debug = {"binary": binary, "quads": quads}
    if len(quads) < min_inliers:
        return None
    best = None
    for seed in range(len(quads)):
        H, mask, cells = grow_lattice(quads, seed)
        n = int(mask.sum())
        if best is None or n > best[0]:
            best = (n, H, mask, cells)
    n, H, mask, cells = best
    if n < min_inliers:
        return None
    window = choose_window(gray, H, cells[mask])
    if window is None:
        return None
    # Lattice -> board units: shift so the window starts at (0, 0)
    T = np.array([[1, 0, -window[0]], [0, 1, -window[1]], [0, 0, 1]], np.float64)
    H = T @ H
    n_x = 0
    if refine:
        for _ in range(2):
            H = refit_on_board(quads, H)
        H, n_x = refine_with_xcorners(gray, H)
    H, corners = canonicalize(H)
    debug.update(inlier_quads=[q for q, m in zip(quads, mask) if m], xcorners=n_x)
    return BoardDetection(H=H, corners=corners, inliers=n, debug=debug)
