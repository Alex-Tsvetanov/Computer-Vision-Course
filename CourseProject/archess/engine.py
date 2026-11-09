"""Stockfish in a background thread so the video never stalls.

Install: `brew install stockfish` (or set STOCKFISH_PATH). Without it the app still tracks the
game, it just draws no suggestion.
"""
import os
import shutil
import threading

import chess
import chess.engine


def find_stockfish():
    return os.environ.get("STOCKFISH_PATH") or shutil.which("stockfish")


class EngineWorker:
    def __init__(self, think_time=0.5):
        self.think_time = think_time
        self.path = find_stockfish()
        self.engine = None
        self.lock = threading.Lock()
        self.fen = None
        self.result = None            # (fen, best_move, score_text)
        self._wake = threading.Event()
        self._stop = False
        if self.path:
            self.engine = chess.engine.SimpleEngine.popen_uci(self.path)
            threading.Thread(target=self._run, daemon=True).start()

    @property
    def available(self):
        return self.engine is not None

    def request(self, board):
        with self.lock:
            self.fen = board.fen()
        self._wake.set()

    def best_for(self, board):
        """Latest result if it belongs to this exact position."""
        with self.lock:
            if self.result and self.result[0] == board.fen():
                return self.result[1], self.result[2]
        return None, ""

    def _run(self):
        while not self._stop:
            self._wake.wait()
            self._wake.clear()
            with self.lock:
                fen = self.fen
            board = chess.Board(fen)
            if board.is_game_over():
                with self.lock:
                    self.result = (fen, None, board.result())
                continue
            info = self.engine.analyse(board, chess.engine.Limit(time=self.think_time))
            pv = info.get("pv") or [None]
            score = info["score"].white()
            text = f"#{score.mate()}" if score.is_mate() else f"{score.score() / 100:+.2f}"
            with self.lock:
                self.result = (fen, pv[0], text)

    def close(self):
        self._stop = True
        self._wake.set()
        if self.engine:
            self.engine.quit()
