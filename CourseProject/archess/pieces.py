"""Piece recognition (lectures 9-11) - the stretch goal.

Move tracking from a known start position needs only occupancy (see moves.py). Recognising the
piece on each square lets the app start from ANY position and double-checks the tracker.

Plan for the report - compare three recognisers on the same auto-labelled dataset:
  1. template matching against one reference crop per piece     (lecture 9, model-based)
  2. HOG features + SVM                                          (lecture 10, implemented here)
  3. small CNN (e.g. fine-tuned MobileNet, exported to ONNX and run with cv.dnn)  (lecture 11, TODO)

Labels: "empty" or a FEN letter (P N B R Q K for white, p n b r q k for black).
Dataset: tools/collect_dataset.py saves square crops labelled from a known position.
"""
import os

import cv2 as cv
import numpy as np

from .geometry import SQUARE_PX

LABELS = ["empty", "P", "N", "B", "R", "Q", "K", "p", "n", "b", "r", "q", "k"]

_HOG = cv.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9)


def square_image(warped, row, col, pad=0.25):
    """Square crop enlarged upwards by `pad` squares, because tall pieces lean into the square behind."""
    y0 = max(0, int((row - pad) * SQUARE_PX))
    y1 = (row + 1) * SQUARE_PX
    x0, x1 = col * SQUARE_PX, (col + 1) * SQUARE_PX
    crop = warped[y0:y1, x0:x1]
    return cv.resize(crop, (64, 64), interpolation=cv.INTER_AREA)


def hog_features(img):
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY) if img.ndim == 3 else img
    gray = cv.resize(gray, (64, 64))
    return _HOG.compute(gray).ravel()


class HogSvmClassifier:
    def __init__(self, model_path=None):
        self.svm = cv.ml.SVM_load(model_path) if model_path and os.path.exists(model_path) else None

    @property
    def ready(self):
        return self.svm is not None

    def train(self, images, labels, model_path=None):
        X = np.float32([hog_features(im) for im in images])
        y = np.int32([LABELS.index(lb) for lb in labels])
        svm = cv.ml.SVM_create()
        svm.setType(cv.ml.SVM_C_SVC)
        svm.setKernel(cv.ml.SVM_RBF)
        svm.trainAuto(cv.ml.TrainData_create(X, cv.ml.ROW_SAMPLE, y), kFold=5)
        self.svm = svm
        if model_path:
            svm.save(model_path)
        return svm

    def predict(self, images):
        X = np.float32([hog_features(im) for im in images])
        _, out = self.svm.predict(X)
        return [LABELS[int(i)] for i in out.ravel()]

    def predict_board(self, warped):
        imgs = [square_image(warped, r, c) for r in range(8) for c in range(8)]
        return np.array(self.predict(imgs)).reshape(8, 8)


def board_to_fen_placement(labels):
    """8x8 label grid (standard orientation) -> FEN piece-placement field."""
    rows = []
    for r in range(8):
        s, empty = "", 0
        for c in range(8):
            if labels[r][c] == "empty":
                empty += 1
            else:
                s += (str(empty) if empty else "") + labels[r][c]
                empty = 0
        rows.append(s + (str(empty) if empty else ""))
    return "/".join(rows)
