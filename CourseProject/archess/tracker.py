"""Follow the game frame by frame.

A move is only read when the scene has been still for a while (no hand over the board):
the motion gate compares consecutive warped frames (frame differencing).
"""
from dataclasses import dataclass

import chess
import cv2 as cv
import numpy as np

from .moves import infer_move, occupancy_of
from .occupancy import OccupancyModel


class MotionGate:
    def __init__(self, threshold=6.0, stable_frames=8):
        self.threshold = threshold
        self.stable_frames = stable_frames
        self.prev = None
        self.still = 0
        self.level = 0.0

    def update(self, warped):
        small = cv.resize(cv.cvtColor(warped, cv.COLOR_BGR2GRAY), (64, 64), interpolation=cv.INTER_AREA)
        small = cv.GaussianBlur(small, (3, 3), 0).astype(np.float32)
        self.level = 0.0 if self.prev is None else float(np.abs(small - self.prev).mean())
        self.prev = small
        self.still = self.still + 1 if self.level < self.threshold else 0
        return self.still >= self.stable_frames


@dataclass
class Event:
    kind: str                  # "move", "unrecognized", "moving", "idle"
    move: chess.Move | None = None
    detail: str = ""


class GameTracker:
    def __init__(self, fen=chess.STARTING_FEN):
        self.board = chess.Board(fen)
        self.occupancy = OccupancyModel()
        self.gate = MotionGate()
        self.reference = None          # last stable warp that matched the board
        self.last_observed = None
        self.last_scores = None

    def calibrate(self, warped):
        info = self.occupancy.calibrate(warped, occupancy_of(self.board))
        self.reference = warped.copy()
        return info

    def reset(self, fen=chess.STARTING_FEN):
        self.board = chess.Board(fen)
        self.reference = None

    def undo(self):
        if self.board.move_stack:
            self.board.pop()

    def step(self, warped):
        if not self.gate.update(warped):
            return Event("moving", detail=f"motion {self.gate.level:.1f}")
        observed, scores = self.occupancy.predict(warped)
        self.last_observed, self.last_scores = observed, scores
        expected = occupancy_of(self.board)
        if np.array_equal(observed, expected):
            self.reference = warped.copy()     # follow slow lighting changes
            return Event("idle")
        move, ranked = infer_move(self.board, observed, self.reference, warped)
        if move is None:
            diff = int((observed != expected).sum())
            return Event("unrecognized", detail=f"{diff} squares differ from the expected position")
        san = self.board.san(move)
        self.board.push(move)
        self.reference = warped.copy()
        note = f" ({len(ranked)} candidates)" if len(ranked) > 1 else ""
        return Event("move", move=move, detail=san + note)
