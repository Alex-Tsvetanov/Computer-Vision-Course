"""Generate the labelled shape images for task 1.5 (contour classifier).

Writes, deterministically (fixed seeds), into ../data/:
    shapes_train.png  + shapes_train_labels.csv   15 shapes per class, seed 1
    shapes_test.png   + shapes_test_labels.csv     8 shapes per class, seed 2
    shapes_test_hard.jpg + shapes_test_hard_labels.csv
                                                   8 shapes per class, seed 3, a wider size range than in
                                                   training (much smaller and larger shapes), blurred, with noise,
                                                   saved as JPEG (quality 90)

Seven classes: circle, ellipse, triangle, square, rectangle, hexagon, star. Every shape gets a random size,
rotation, colour (gray level of at least 60, so threshold 10 separates it from the black background) and a
small random offset inside its grid cell; the cells are shuffled, so classes are mixed over the image.
Triangles have jittered vertices and stars a random inner/outer radius ratio, so shapes within a class differ.
The CSV has one row per shape: class, cx, cy (the point the shape was drawn around, inside the shape).

    python generate_shapes.py          # the C++ version reads the same committed images
"""
import math
import os

import numpy as np
import cv2 as cv

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "..", "data")

CLASSES = ["circle", "ellipse", "triangle", "square", "rectangle", "hexagon", "star"]


def regular(n, r, phase=0.0):
    t = phase + np.arange(n) * 2 * math.pi / n
    return np.column_stack([r * np.cos(t), r * np.sin(t)])


def shape_polygon(cls, R, rng):
    """Polygon (N x 2, centred on 0) of one shape with 'radius' R, before rotation."""
    if cls == "circle":
        return regular(180, R)
    if cls == "ellipse":
        p = regular(180, R)
        p[:, 1] *= rng.uniform(0.15, 0.75)
        return p
    if cls == "triangle":
        t = np.radians(np.array([90, 210, 330]) + rng.uniform(-12, 12, 3))
        r = R * rng.uniform(0.9, 1.1, 3)
        return np.column_stack([r * np.cos(t), r * np.sin(t)])
    if cls == "square":
        s = R * 0.8
        return np.array([[-s, -s], [s, -s], [s, s], [-s, s]])
    if cls == "rectangle":
        w, h = R, R * rng.uniform(0.15, 0.7)
        return np.array([[-w, -h], [w, -h], [w, h], [-w, h]])
    if cls == "hexagon":
        return regular(6, R)
    if cls == "star":
        outer = regular(5, R, -math.pi / 2)
        inner = regular(5, R * rng.uniform(0.38, 0.5), -math.pi / 2 + math.pi / 5)
        return np.stack([outer, inner], axis=1).reshape(-1, 2)
    raise ValueError(cls)


def random_colour(rng):
    while True:
        bgr = rng.randint(0, 256, 3)
        gray = 0.114 * bgr[0] + 0.587 * bgr[1] + 0.299 * bgr[2]
        if gray >= 60:
            return tuple(int(c) for c in bgr)


def generate(name, per_class, cols, seed, r_range=(22, 50), cell=130, noise=0.0, ext="png"):
    rng = np.random.RandomState(seed)
    labels = [c for c in CLASSES for _ in range(per_class)]
    rng.shuffle(labels)
    rows = math.ceil(len(labels) / cols)
    img = np.zeros((rows * cell, cols * cell, 3), np.uint8)
    records = []
    for i, cls in enumerate(labels):
        R = rng.uniform(*r_range)
        a = rng.uniform(0, 2 * math.pi)
        rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        cx = (i % cols + 0.5) * cell + rng.uniform(-6, 6)
        cy = (i // cols + 0.5) * cell + rng.uniform(-6, 6)
        pts = shape_polygon(cls, R, rng) @ rot.T + (cx, cy)
        # sub-pixel vertices (shift = 4 fractional bits), anti-aliased edges
        cv.fillPoly(img, [np.round(pts * 16).astype(np.int32)], random_colour(rng), cv.LINE_AA, 4)
        records.append((cls, cx, cy))

    if noise > 0:
        img = cv.GaussianBlur(img, (5, 5), 0)
        img = np.clip(img + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
    cv.imwrite(os.path.join(DATA_DIR, f"{name}.{ext}"), img, [cv.IMWRITE_JPEG_QUALITY, 90] if ext == "jpg" else [])
    with open(os.path.join(DATA_DIR, f"{name}_labels.csv"), "w") as f:
        f.write("class,cx,cy\n")
        for cls, cx, cy in records:
            f.write(f"{cls},{cx:.1f},{cy:.1f}\n")
    print(f"wrote data/{name}.{ext} ({img.shape[1]}x{img.shape[0]}, {len(records)} shapes) and data/{name}_labels.csv")


if __name__ == "__main__":
    generate("shapes_train", per_class=15, cols=15, seed=1)
    generate("shapes_test", per_class=8, cols=8, seed=2)
    generate("shapes_test_hard", per_class=8, cols=8, seed=3, r_range=(12, 64), cell=150, noise=8, ext="jpg")
