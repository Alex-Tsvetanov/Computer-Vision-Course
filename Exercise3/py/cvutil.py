"""Small helpers shared by the Exercise 3 scripts.

Every script can run in two modes:
  * interactive (default) - windows are shown with cv.imshow, as in the tutorials;
  * headless (--headless) - nothing is shown, results are only written to output/.
In both modes every displayed image is also saved to output/.
"""
import argparse
import os

import numpy as np
import cv2 as cv

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "..", "data")
OUTPUT_DIR = os.path.join(HERE, "output")


def parser(description, default_image):
    p = argparse.ArgumentParser(description=description)
    if default_image is not None:
        p.add_argument("image", nargs="?", default=default_image,
                       help=f"input image (default: ../data/{default_image})")
    p.add_argument("--headless", action="store_true",
                   help="do not open windows, only save results to output/")
    return p


def load(name, flags=cv.IMREAD_COLOR):
    path = name if os.path.exists(name) else os.path.join(DATA_DIR, name)
    img = cv.imread(path, flags)
    if img is None:
        raise SystemExit(f"Could not read the image: {path}")
    return img


def stem(name):
    return os.path.splitext(os.path.basename(name))[0]


def save_path(filename):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    return os.path.join(OUTPUT_DIR, filename)


def save(filename, img):
    path = save_path(filename)
    cv.imwrite(path, img)
    print(f"saved {os.path.relpath(path, HERE)}")
    return path


def show(window, img, filename, headless):
    save(filename, img)
    if not headless:
        cv.imshow(window, img)


def colors(n):
    """n distinct BGR colours (hues spread around the HSV circle), the same in the C++ version."""
    hsv = np.zeros((1, max(n, 1), 3), np.uint8)
    for i in range(n):
        hsv[0, i] = ((i * 47) % 180, 200 + (i * 31) % 56, 255 - (i * 53) % 96)
    bgr = cv.cvtColor(hsv, cv.COLOR_HSV2BGR)[0]
    return [tuple(int(c) for c in bgr[i]) for i in range(n)]


def put_label(img, text, org, scale=0.5, color=(0, 0, 0)):
    """Text with a white outline, readable on any background."""
    cv.putText(img, text, org, cv.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 3, cv.LINE_AA)
    cv.putText(img, text, org, cv.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv.LINE_AA)
