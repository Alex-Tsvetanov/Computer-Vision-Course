"""Small helpers shared by the Exercise 5 scripts.

Every script can run in two modes:
  * interactive (default) - windows are shown with cv.imshow, as in the tutorials;
  * headless (--headless) - nothing is shown, results are only written to output/.
In both modes every displayed image is also saved to output/.
"""
import argparse
import os

import cv2 as cv

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "..", "data")
MODELS_DIR = os.path.join(HERE, "..", "models")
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


def model_path(filename):
    path = os.path.join(MODELS_DIR, filename)
    if not os.path.exists(path):
        raise SystemExit(f"Missing model file {path}; run py/download_models.sh first")
    return path
