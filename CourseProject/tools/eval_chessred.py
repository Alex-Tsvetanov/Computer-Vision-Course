"""Evaluate board detection on real photos from ChessReD2K (hand-labelled board corners).

    python tools/eval_chessred.py                    # all 2,078 labelled images
    python tools/eval_chessred.py --limit 200        # quick run on an even sample
    python tools/eval_chessred.py --split test       # only the ChessReD2K test split

Metrics, per image:
  * found        - detect_board returned a board
  * corner error - max distance between detected and labelled corners, in board SQUARES
                   (so it is independent of image size), taking the best of the 4 rotations.
                   This measures geometry only.
  * correct      - found and corner error < --tol squares (default 0.25)
  * orientation  - only for move 0 (starting position), where auto_orient applies: is a8 in
                   the right corner? Mid-game the app keeps the orientation fixed at calibration.

Writes output/eval_chessred/<method>/results.csv, summary.txt, and images of the worst cases
(green = label, red = detection, red dot = detected a8).
Dataset: Masouris & van Gemert, "End-to-End Chess Recognition", 2023 (CC BY-NC-SA 4.0).
"""
import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict
from multiprocessing import Pool

import cv2 as cv
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from archess.board_detect import BOARD_CORNERS, ROT90, detect_board  # noqa: E402
from archess.board_quads import detect_board_quads  # noqa: E402
from archess.orientation import auto_orient  # noqa: E402

DATA = os.path.join(ROOT, "datasets", "chessred")
OUT_ROOT = os.path.join(ROOT, "output", "eval_chessred")
# Label names are from White's view; board units: (0,0)=a8, (8,0)=h8, (8,8)=h1, (0,8)=a1
LABEL_ORDER = ["top_left", "top_right", "bottom_right", "bottom_left"]


def corners_of(H):
    return cv.perspectiveTransform(BOARD_CORNERS.reshape(-1, 1, 2), np.linalg.inv(H)).reshape(-1, 2)


def square_size(gt):
    x, y = gt[:, 0], gt[:, 1]
    area = 0.5 * abs(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    return np.sqrt(area) / 8


def evaluate(job):
    img_info, gt, max_side, method = job
    t0 = time.time()
    img = cv.imread(os.path.join(DATA, img_info["path"]))
    scale = max_side / max(img.shape[:2])
    small = cv.resize(img, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    t1 = time.time()
    det = detect_board_quads(small) if method == "quads" else detect_board(small)
    t2 = time.time()
    row = {"id": img_info["id"], "path": img_info["path"], "camera": img_info["camera"],
           "game": img_info["game_id"], "move": img_info["move_id"], "found": det is not None,
           "inliers": det.inliers if det else 0, "err_sq": np.nan, "orient_ok": "",
           "detect_ms": round(1000 * (t2 - t1)), "pred": ""}
    if det is None:
        return row
    sq = square_size(gt)
    errs, Hk = [], det.H
    for _ in range(4):
        errs.append(np.linalg.norm(corners_of(Hk) / scale - gt, axis=1).max() / sq)
        Hk = ROT90 @ Hk
    k = int(np.argmin(errs))
    row["err_sq"] = round(float(errs[k]), 3)
    H = det.H
    if img_info["move_id"] == 0 and errs[k] < 0.25:      # orientation only means something if geometry is right
        H = auto_orient(small, det.H)
        row["orient_ok"] = bool(np.linalg.norm(corners_of(H) / scale - gt, axis=1).max() / sq < 0.5)
    row["pred"] = json.dumps((corners_of(H) / scale).round(1).tolist())
    return row


def draw_case(row, gt, path):
    img = cv.imread(os.path.join(DATA, row["path"]))
    cv.polylines(img, [gt.astype(np.int32)], True, (0, 255, 0), 8, cv.LINE_AA)
    cv.circle(img, tuple(gt[0].astype(int)), 25, (0, 255, 0), -1)
    if row["pred"]:
        p = np.array(json.loads(row["pred"]))
        cv.polylines(img, [p.astype(np.int32)], True, (0, 0, 255), 8, cv.LINE_AA)
        cv.circle(img, tuple(p[0].astype(int)), 18, (0, 0, 255), -1)
    label = f"G{row['game']} move {row['move']} {row['camera']}: " + \
            (f"err {row['err_sq']:.2f} sq, {row['inliers']} inliers" if row["found"] else "NOT FOUND")
    img = cv.resize(img, None, fx=1024 / max(img.shape[:2]), fy=1024 / max(img.shape[:2]))
    cv.putText(img, label, (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv.LINE_AA)
    cv.putText(img, label, (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv.LINE_AA)
    cv.imwrite(path, img)


def summarize(rows, tol):
    lines = []

    def block(name, rs):
        n = len(rs)
        found = sum(r["found"] for r in rs)
        ok = sum(r["found"] and r["err_sq"] < tol for r in rs)
        errs = [r["err_sq"] for r in rs if r["found"] and r["err_sq"] < tol]
        med = f"{np.median(errs):.3f}" if errs else "-"
        lines.append(f"{name:<22} {n:>5}  found {100 * found / n:5.1f}%  correct {100 * ok / n:5.1f}%"
                     f"  median err (correct) {med} sq")

    block("ALL", rows)
    by_cam = defaultdict(list)
    for r in rows:
        by_cam[r["camera"]].append(r)
    for cam, rs in sorted(by_cam.items()):
        block(cam, rs)
    starts = [r for r in rows if r["orient_ok"] != ""]
    if starts:
        o = sum(r["orient_ok"] is True for r in starts)
        lines.append(f"orientation at move 0: {o}/{len(starts)} correct (starting positions with correct geometry)")
    ms = [r["detect_ms"] for r in rows]
    lines.append(f"detection time: median {np.median(ms):.0f} ms, p95 {np.percentile(ms, 95):.0f} ms")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", choices=["quads", "hough"], default="quads")
    ap.add_argument("--split", choices=["all", "train", "val", "test"], default="all")
    ap.add_argument("--limit", type=int, default=0, help="evenly sample this many images")
    ap.add_argument("--max-side", type=int, default=1024, help="resize before detection")
    ap.add_argument("--tol", type=float, default=0.25, help="max corner error in squares to count as correct")
    ap.add_argument("--worst", type=int, default=24, help="how many failure images to save")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()

    ann = json.load(open(os.path.join(DATA, "annotations.json")))
    images = {i["id"]: i for i in ann["images"]}
    gts = {c["image_id"]: np.array([c["corners"][k] for k in LABEL_ORDER], np.float64)
           for c in ann["annotations"]["corners"]}
    ids = sorted(gts)
    if args.split != "all":
        keep = set(ann["splits"]["chessred2k"][args.split]["image_ids"])
        ids = [i for i in ids if i in keep]
    if args.limit:
        ids = [ids[int(j)] for j in np.linspace(0, len(ids) - 1, args.limit)]

    jobs = [(images[i], gts[i], args.max_side, args.method) for i in ids]
    t = time.time()
    rows = []
    with Pool(args.workers) as pool:
        for n, row in enumerate(pool.imap_unordered(evaluate, jobs, chunksize=4), 1):
            rows.append(row)
            if n % 100 == 0 or n == len(jobs):
                print(f"  {n}/{len(jobs)}  ({time.time() - t:.0f} s)", flush=True)
    rows.sort(key=lambda r: r["id"])

    OUT = os.path.join(OUT_ROOT, args.method)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    summary = summarize(rows, args.tol)
    header = f"ChessReD2K board detection ({args.method}), split={args.split}, {len(rows)} images, max side {args.max_side}px, tol {args.tol} squares"
    open(os.path.join(OUT, "summary.txt"), "w").write(header + "\n" + summary + "\n")
    print(header)
    print(summary)

    # Worst cases: not found first, then largest error
    fails = sorted([r for r in rows if not (r["found"] and r["err_sq"] < args.tol)],
                   key=lambda r: (r["found"], -(r["err_sq"] if r["found"] else 0)))
    cases = os.path.join(OUT, "failures")
    os.makedirs(cases, exist_ok=True)
    for f in os.listdir(cases):
        os.remove(os.path.join(cases, f))
    step = max(1, len(fails) // args.worst) if fails else 1
    for r in fails[::step][:args.worst]:
        draw_case(r, gts[r["id"]], os.path.join(cases, f"G{r['game']:03d}_M{r['move']:03d}.jpg"))
    print(f"results in {os.path.relpath(OUT)}")


if __name__ == "__main__":
    main()
