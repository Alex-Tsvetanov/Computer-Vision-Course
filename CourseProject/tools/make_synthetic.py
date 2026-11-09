"""Write synthetic camera frames (board + flat pieces) for testing without a camera.

    python tools/make_synthetic.py                       # starting position
    python tools/make_synthetic.py --moves e4 e5 Nf3     # after some moves
    python tools/make_synthetic.py --rotate 1 --seed 3   # board turned 90 degrees, other perspective
"""
import argparse
import os
import sys

import chess
import cv2 as cv

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from archess.synthetic import camera_frame  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--moves", nargs="*", default=[])
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--rotate", type=int, default=0, help="quarter turns of the board")
ap.add_argument("--out", default="data/synthetic.png")
args = ap.parse_args()

board = chess.Board()
for san in args.moves:
    board.push_san(san)
frame, _ = camera_frame(board, rng=args.seed, rotation_quarters=args.rotate)
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
cv.imwrite(args.out, frame)
print(f"wrote {args.out}  ({board.fen()})")
