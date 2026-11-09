"""End-to-end checks on synthetic frames: board detection, orientation, occupancy, move tracking."""
import os
import sys

import chess
import cv2 as cv
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from archess.board_detect import BOARD_CORNERS, detect_board  # noqa: E402
from archess.board_quads import detect_board_quads  # noqa: E402
from archess.detect import find_board  # noqa: E402
from archess.geometry import warp_board  # noqa: E402
from archess.moves import infer_move, occupancy_of  # noqa: E402
from archess.orientation import auto_orient  # noqa: E402
from archess.synthetic import camera_frame  # noqa: E402
from archess.tracker import GameTracker  # noqa: E402


def corner_error(H, H_true):
    a = cv.perspectiveTransform(BOARD_CORNERS.reshape(-1, 1, 2), np.linalg.inv(H)).reshape(-1, 2)
    b = cv.perspectiveTransform(BOARD_CORNERS.reshape(-1, 1, 2), np.linalg.inv(H_true)).reshape(-1, 2)
    return float(np.abs(a - b).max())


@pytest.mark.parametrize("detector", [detect_board, detect_board_quads], ids=["hough", "quads"])
def test_detection_rate(detector):
    good = 0
    for seed in range(5):
        for k in range(4):
            frame, H_true = camera_frame(chess.Board(), rng=seed, rotation_quarters=k)
            det = detector(frame)
            if det and corner_error(auto_orient(frame, det.H), H_true) < 5:
                good += 1
    assert good >= 16, f"only {good}/20 boards found and oriented"


@pytest.mark.parametrize("before,expected", [
    ([], "e2e4"),
    (["e4", "d5"], "e4d5"),                                # capture
    (["e4", "e5", "Nf3", "Nc6", "Bc4", "Nf6"], "e1g1"),    # castling
    (["e4", "a6", "e5", "d5"], "e5d6"),                    # en passant
])
def test_infer_move_from_occupancy(before, expected):
    board = chess.Board()
    for san in before:
        board.push_san(san)
    truth = chess.Move.from_uci(expected)
    after = board.copy()
    after.push(truth)
    move, _ = infer_move(board, occupancy_of(after))
    assert move == truth


def test_tracker_follows_game():
    seed = 1
    board = chess.Board()
    frame, H_true = camera_frame(board, rng=seed)
    tracker = GameTracker()
    H = auto_orient(frame, find_board(frame).H)
    tracker.calibrate(warp_board(frame, H))
    for san in ["e4", "e5", "Nf3", "Nc6", "Bb5", "a6", "Bxc6", "dxc6", "O-O"]:
        board.push_san(san)
        # Same camera pose, fresh noise each frame
        for t in range(12):
            f, _ = camera_frame(board, rng=seed, noise=4)
            f = np.clip(f.astype(int) + np.random.default_rng(t).normal(0, 2, f.shape), 0, 255).astype(np.uint8)
            tracker.step(warp_board(f, H))
    assert tracker.board.fen() == board.fen()
