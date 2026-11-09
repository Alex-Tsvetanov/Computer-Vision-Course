"""Collect auto-labelled square crops for piece recognition (pieces.py).

Set up a known position (default: the starting position, or pass --fen), then:
    python tools/collect_dataset.py --source 0
    c      detect the board
    space  save all 64 labelled crops of the current frame (move the camera / light between saves)
    q      quit
Crops go to dataset/<label>/<n>.png, with label "empty" or a FEN letter.
Change the position (or --fen) between sessions to get every piece on light and dark squares.
"""
import argparse
import os
import sys

import chess
import cv2 as cv

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from archess.board_detect import detect_board  # noqa: E402
from archess.geometry import warp_board  # noqa: E402
from archess.moves import square_to_rc  # noqa: E402
from archess.orientation import auto_orient  # noqa: E402
from archess.pieces import square_image  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--source", default="0")
ap.add_argument("--fen", default=chess.STARTING_FEN)
ap.add_argument("--out", default=os.path.join(ROOT, "dataset"))
args = ap.parse_args()

board = chess.Board(args.fen)
labels = [["empty"] * 8 for _ in range(8)]
for sq, piece in board.piece_map().items():
    r, c = square_to_rc(sq)
    labels[r][c] = piece.symbol()

cap = cv.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
H, saved = None, 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    view = frame.copy()
    if H is not None:
        cv.imshow("warped", warp_board(frame, H))
    cv.putText(view, f"saved {saved} frames - c: detect, space: save, q: quit", (10, 25),
               cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv.imshow("collect", view)
    key = cv.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key == ord("c"):
        det = detect_board(frame)
        H = auto_orient(frame, det.H) if det else None
    if key == ord(" ") and H is not None:
        warped = warp_board(frame, H)
        for r in range(8):
            for c in range(8):
                d = os.path.join(args.out, labels[r][c] if labels[r][c] == "empty" or labels[r][c].isupper()
                                 else "b_" + labels[r][c])   # case-insensitive file systems: b_ = black
                os.makedirs(d, exist_ok=True)
                n = len(os.listdir(d))
                cv.imwrite(os.path.join(d, f"{n:05d}.png"), square_image(warped, r, c))
        saved += 1
cv.destroyAllWindows()
