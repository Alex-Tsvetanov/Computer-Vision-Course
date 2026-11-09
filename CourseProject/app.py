"""AR chess analyzer - live app.

    python app.py                      # default webcam
    python app.py --source 1           # another camera
    python app.py --source game.mp4    # recorded video (good as a demo backup)
    python app.py --source synthetic   # generated frames, no camera needed

Keys:
    c  detect the board (put it in the starting position first)
    m  manual board: click the 4 board corners, clockwise from the top-left
    o  rotate the board mapping by 90 degrees (if a8 is in the wrong corner)
    r  reset the game          u  undo the last move
    d  toggle debug windows    s  save a screenshot to output/
    space  pause               q / Esc  quit
"""
import argparse
import os
import time

import chess
import cv2 as cv

from archess import overlay
from archess.board_detect import draw_lines, homography_from_corners
from archess.detect import find_board
from archess.engine import EngineWorker
from archess.geometry import warp_board
from archess.orientation import auto_orient, rotate
from archess.tracker import GameTracker

HERE = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(HERE, "output")
WIN = "AR chess"


class SyntheticSource:
    """Plays a short scripted game on generated frames, with a fake 'hand' between moves."""

    def __init__(self, moves=("e4", "e5", "Nf3", "Nc6", "Bb5", "a6", "Bxc6", "dxc6", "O-O")):
        from archess.synthetic import camera_frame
        self.camera_frame = camera_frame
        self.board = chess.Board()
        self.moves = list(moves)
        self.t = 0

    def read(self):
        self.t += 1
        if self.t % 45 == 0 and self.moves:
            self.board.push_san(self.moves.pop(0))
        frame, _ = self.camera_frame(self.board, rng=self.t, rotation_quarters=0, noise=4)
        if self.t % 45 > 35:                                     # a "hand" passes over the board
            cv.circle(frame, (480 + 8 * (self.t % 45 - 40), 360), 140, (120, 160, 200), -1)
        return True, frame


def open_source(src):
    if src == "synthetic":
        return SyntheticSource()
    cap = cv.VideoCapture(int(src) if src.isdigit() else src)
    if not cap.isOpened():
        raise SystemExit(f"cannot open video source {src!r}")
    cap.set(cv.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, 720)
    return cap


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="0", help="camera index, video file or 'synthetic'")
    ap.add_argument("--fen", default=chess.STARTING_FEN, help="position on the board when you press c")
    ap.add_argument("--think", type=float, default=0.5, help="engine time per position, seconds")
    args = ap.parse_args()

    cap = open_source(args.source)
    tracker = GameTracker(args.fen)
    engine = EngineWorker(args.think)
    H = None
    status = "press c to detect the board" + ("" if engine.available else "  (no stockfish: brew install stockfish)")
    debug, paused, clicks = False, False, []
    frame = None

    def on_mouse(event, x, y, *_):
        if event == cv.EVENT_LBUTTONDOWN and manual and len(clicks) < 4:
            clicks.append((x, y))

    cv.namedWindow(WIN)
    cv.setMouseCallback(WIN, on_mouse)
    manual = False
    last_requested = None

    while True:
        if not paused or frame is None:
            ok, frame = cap.read()
            if not ok:
                break
        view = frame.copy()

        if manual:
            for p in clicks:
                cv.circle(view, p, 6, (0, 255, 255), -1)
            status = f"click board corner {len(clicks) + 1}/4 (clockwise from top-left)"
            if len(clicks) == 4:
                H = auto_orient(frame, homography_from_corners(clicks))
                info = tracker.calibrate(warp_board(frame, H))
                status = f"board set manually, threshold {info['threshold']:.1f}"
                manual = False

        if H is not None and not manual:
            warped = warp_board(frame, H)
            ev = tracker.step(warped) if not paused else None
            if ev and ev.kind == "move":
                status = f"move: {ev.detail}"
            elif ev and ev.kind == "unrecognized":
                status = f"?? {ev.detail}"

            board = tracker.board
            if engine.available and board.fen() != last_requested:
                engine.request(board)
                last_requested = board.fen()
            best, score = engine.best_for(board) if engine.available else (None, "")

            overlay.draw_grid(view, H)
            if board.move_stack:
                last = board.peek()
                overlay.fill_square(view, H, last.from_square, (0, 220, 255), 0.3)
                overlay.fill_square(view, H, last.to_square, (0, 220, 255), 0.3)
            if best is not None:
                overlay.draw_move_arrow(view, H, best)
            if debug and tracker.last_observed is not None:
                overlay.draw_occupancy(view, H, tracker.last_observed)
            side = "White" if board.turn else "Black"
            overlay.draw_hud(view, [
                status,
                f"{side} to move   eval {score}   best {board.san(best) if best else '-'}",
                overlay.move_list(board),
                f"motion {tracker.gate.level:.1f}" + ("  [paused]" if paused else ""),
            ])
            if debug:
                cv.imshow("warped", warped)
        else:
            overlay.draw_hud(view, [status])

        cv.imshow(WIN, view)
        key = cv.waitKey(1 if not isinstance(cap, SyntheticSource) else 30) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("c"):
            t = time.time()
            det = find_board(frame)
            if det is None:
                status = "board not found - try better light, a steadier view, or m for manual"
            else:
                H = auto_orient(frame, det.H)
                tracker.reset(args.fen)
                tracker.calibrate(warp_board(frame, H))
                status = f"board found ({det.inliers}/81 grid points, {1000 * (time.time() - t):.0f} ms)"
                if debug and "fam_a" in det.debug:
                    dbg = frame.copy()
                    draw_lines(dbg, det.debug["fam_a"], (0, 0, 255))
                    draw_lines(dbg, det.debug["fam_b"], (255, 0, 0))
                    cv.imshow("edges", det.debug["edges"])
                    cv.imshow("hough", dbg)
        elif key == ord("m"):
            manual, clicks[:] = True, []
        elif key == ord("o") and H is not None:
            H = rotate(H)
            tracker.reset(args.fen)
            tracker.calibrate(warp_board(frame, H))
        elif key == ord("r"):
            tracker.reset(args.fen)
            if H is not None:
                tracker.calibrate(warp_board(frame, H))
            status = "game reset"
        elif key == ord("u"):
            tracker.undo()
        elif key == ord("d"):
            debug = not debug
            if not debug:
                cv.destroyAllWindows()
                cv.namedWindow(WIN)
                cv.setMouseCallback(WIN, on_mouse)
        elif key == ord("s"):
            os.makedirs(OUTPUT_DIR, exist_ok=True)
            path = os.path.join(OUTPUT_DIR, time.strftime("shot_%Y%m%d_%H%M%S.png"))
            cv.imwrite(path, view)
            status = f"saved {os.path.relpath(path, HERE)}"
        elif key == ord(" "):
            paused = not paused

    engine.close()
    cv.destroyAllWindows()


if __name__ == "__main__":
    main()
