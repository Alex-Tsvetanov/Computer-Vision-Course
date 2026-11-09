"""Train the HOG + SVM piece classifier on dataset/ and report held-out accuracy.

    python tools/train_hog_svm.py            # writes models/hog_svm.yml
Folder names: "empty", white pieces "P N B R Q K", black pieces "b_p b_n ..." (see collect_dataset.py).
"""
import os
import sys

import cv2 as cv
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from archess.pieces import LABELS, HogSvmClassifier  # noqa: E402

data_dir = os.path.join(ROOT, "dataset")
images, labels = [], []
for folder in sorted(os.listdir(data_dir)):
    label = folder[2:] if folder.startswith("b_") else folder
    if label not in LABELS:
        continue
    for f in os.listdir(os.path.join(data_dir, folder)):
        images.append(cv.imread(os.path.join(data_dir, folder, f)))
        labels.append(label)
if not images:
    raise SystemExit("no data - run tools/collect_dataset.py first")

rng = np.random.default_rng(0)
idx = rng.permutation(len(images))
split = int(0.8 * len(idx))
train, test = idx[:split], idx[split:]

os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
clf = HogSvmClassifier()
clf.train([images[i] for i in train], [labels[i] for i in train], os.path.join(ROOT, "models", "hog_svm.yml"))
pred = clf.predict([images[i] for i in test])
truth = [labels[i] for i in test]
acc = np.mean([p == t for p, t in zip(pred, truth)])
print(f"{len(train)} train / {len(test)} test, accuracy {acc:.3f}")

# Confusion matrix for the report
present = [lb for lb in LABELS if lb in truth or lb in pred]
cm = np.zeros((len(present), len(present)), int)
for p, t in zip(pred, truth):
    cm[present.index(t), present.index(p)] += 1
print("rows = truth, cols = predicted")
print("       " + " ".join(f"{lb:>5}" for lb in present))
for lb, row in zip(present, cm):
    print(f"{lb:>6} " + " ".join(f"{v:5d}" for v in row))
