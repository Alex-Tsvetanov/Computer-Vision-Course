"""Task 2.2: shape comparison - Shape Context and Hausdorff distances (shape module), Hu moments (cv.matchShapes).

Python port of the shape module sample modules/shape/samples/shape_example.cpp
(https://docs.opencv.org/4.8.0/d0/d38/modules_2shape_2samples_2shape_example_8cpp-example.html).
The 20 silhouettes in ../data/shape_sample come in pairs of the same object: (1, 2), (3, 4), ... (19, 20).
The query is compared with the 19 others; the sample uses only the Shape Context distance, here the
Hausdorff distance (same 300 sampled contour points) and cv.matchShapes (Hu moment invariants of the
largest outer contour, CONTOURS_MATCH_I1) are compared too.

The shape module is in opencv_contrib: pip install opencv-contrib-python.

    python task2_2_shape_matching.py 5          # query shape_sample/5.png (default 1)
    python task2_2_shape_matching.py --all      # every query; how often the best match is the pair partner
"""
import os

import numpy as np
import cv2 as cv

import cvutil

SHAPE_DIR = os.path.join(cvutil.DATA_DIR, "shape_sample")
N_SHAPES = 20
METHODS = ["shape context", "hausdorff", "hu moments"]


def simple_contour(current_query, n=300):
    """All contour points of the image, padded with repeats to at least n, shuffled; the first n are kept."""
    contours_query, _ = cv.findContours(current_query, cv.RETR_LIST, cv.CHAIN_APPROX_NONE)
    contours_query = np.concatenate(contours_query, axis=0)
    # In case actual number of points is less than n
    if len(contours_query) - 1 < n:
        extra = [contours_query[i % len(contours_query)] for i in range(n - len(contours_query) + 1)]
        contours_query = np.concatenate([contours_query, np.array(extra)], axis=0)
    # Uniformly sampling
    contours_query = np.ascontiguousarray(contours_query)
    cv.randShuffle(contours_query)
    return contours_query[:n].copy()


def load_shape(index):
    path = os.path.join(SHAPE_DIR, f"{index}.png")
    img = cv.imread(path, cv.IMREAD_GRAYSCALE)
    if img is None:
        raise SystemExit(f"Could not read the image: {path}")
    return img


def outer_contour(img):
    """The largest external contour, for cv.matchShapes."""
    contours, _ = cv.findContours(img, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
    return max(contours, key=cv.contourArea)


def compare(query_index, sc, hd, outers, contours, verbose):
    """Distances from the query to all other shapes: {index: (shape context, hausdorff, hu)}."""
    dist = {}
    for ii in range(1, N_SHAPES + 1):
        if ii == query_index:
            continue
        d_sc = sc.computeDistance(contours[query_index], contours[ii])
        d_hd = hd.computeDistance(contours[query_index], contours[ii])
        d_hu = cv.matchShapes(outers[query_index], outers[ii], cv.CONTOURS_MATCH_I1, 0)
        dist[ii] = (d_sc, d_hd, d_hu)
        if verbose:
            print(f"  {ii:>4} {d_sc:>14.4f} {d_hd:>11.2f} {d_hu:>11.4f}")
    return dist


def partner(i):
    return i + 1 if i % 2 == 1 else i - 1


def tile(img, label, color, size=150):
    t = cv.cvtColor(cv.resize(img, (size, size), interpolation=cv.INTER_LINEAR_EXACT), cv.COLOR_GRAY2BGR)
    cv.rectangle(t, (0, 0), (size - 1, size - 1), color, 2)
    cvutil.put_label(t, label, (6, size - 8), 0.45)
    return t


def main():
    p = cvutil.parser(__doc__, None)
    p.add_argument("query", nargs="?", type=int, default=1, help="query shape 1..20 (default 1)")
    p.add_argument("--all", action="store_true", help="run every query and report the accuracy")
    args = p.parse_args()
    if not 1 <= args.query <= N_SHAPES:
        raise SystemExit("query must be between 1 and 20")

    sc = cv.createShapeContextDistanceExtractor()
    hd = cv.createHausdorffDistanceExtractor()
    images = {i: load_shape(i) for i in range(1, N_SHAPES + 1)}
    queries = range(1, N_SHAPES + 1) if args.all else [args.query]
    contours = {i: simple_contour(images[i]) for i in range(1, N_SHAPES + 1)}
    outers = {i: outer_contour(images[i]) for i in range(1, N_SHAPES + 1)}

    correct = [0, 0, 0]
    for q in queries:
        if not args.all:
            print(f"query shape_sample/{q}.png")
            print(f"  {'test':>4} {'shape context':>14} {'hausdorff':>11} {'hu (I1)':>11}")
        dist = compare(q, sc, hd, outers, contours, not args.all)
        best = [min(dist, key=lambda k: dist[k][m]) for m in range(3)]
        for m in range(3):
            correct[m] += best[m] == partner(q)
        print(f"query {q:>2}: best match  " + "  ".join(f"{METHODS[m]} {best[m]:>2}" for m in range(3))
              + f"   (pair partner {partner(q)})")

        # montage: query, then the best match of every method (green = pair partner, red = another shape)
        tiles = [tile(images[q], f"query {q}", (255, 0, 0))]
        for m in range(3):
            ok = best[m] == partner(q)
            tiles.append(tile(images[best[m]], f"{METHODS[m]}: {best[m]}", (0, 160, 0) if ok else (0, 0, 255)))
        if not args.all:
            cvutil.save(f"task2_2_query{q}.png", np.hstack(tiles))

    if args.all:
        print("best match = pair partner: " + ", ".join(f"{METHODS[m]} {correct[m]}/{len(queries)}" for m in range(3)))

    if args.headless or args.all:
        return
    # as in the sample: the query, then the best Shape Context match
    sz = (300, 300)
    cv.imshow("QUERY", cv.resize(images[args.query], sz, interpolation=cv.INTER_LINEAR_EXACT))
    cv.imshow("BEST MATCH", cv.resize(images[best[0]], sz, interpolation=cv.INTER_LINEAR_EXACT))
    cv.moveWindow("BEST MATCH", sz[0] + 50, 0)
    cv.imshow("Best match per method", np.hstack(tiles))
    cv.waitKey(0)
    cv.destroyAllWindows()


if __name__ == "__main__":
    main()
