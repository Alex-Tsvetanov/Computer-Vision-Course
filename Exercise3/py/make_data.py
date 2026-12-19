"""Generate the input files in ../data/ that are not taken from OpenCV.

    smarties.avi        task 1.2: 60-frame MJPG video, a slow pan/zoom/rotation over smarties.png
    blobs.png           task 1.3: dark shapes of different size, elongation, circularity and convexity,
                        plus light circles on a dark panel (for filterByColor)
    map.png, pin.png    task 3:   a street-map-like image with location pins at different scales and
                        rotations and some distractors; the pin template
    text_p.png          task 3:   the letter "p" cropped from imageTextN.png (from "complex" in line 1)

The files are already in data/; run this only to recreate them (the output is deterministic).
"""
import math
import os

import numpy as np
import cv2 as cv

import cvutil

BG = (233, 239, 242)          # map background (BGR), beige
PIN_RED = (53, 67, 219)
PIN_DARK = (30, 30, 140)


def make_video():
    src = cvutil.load("smarties.png")
    h, w = src.shape[:2]
    w -= w % 2                 # even frame size
    path = os.path.join(cvutil.DATA_DIR, "smarties.avi")
    out = cv.VideoWriter(path, cv.VideoWriter_fourcc(*"MJPG"), 15, (w, h))
    n = 60
    for i in range(n):
        t = i / (n - 1)
        angle = 12 * math.sin(2 * math.pi * t)
        scale = 1.0 + 0.25 * math.sin(math.pi * t)
        m = cv.getRotationMatrix2D((w / 2, h / 2), angle, scale)
        m[0, 2] += 25 * math.sin(2 * math.pi * t)
        m[1, 2] += 15 * math.cos(2 * math.pi * t) - 15
        frame = cv.warpAffine(src[:, :w], m, (w, h), flags=cv.INTER_LINEAR, borderMode=cv.BORDER_REFLECT)
        out.write(frame)
    out.release()
    print(f"saved {os.path.relpath(path, cvutil.HERE)} ({n} frames {w}x{h})")


def make_blobs():
    img = np.full((520, 840, 3), 255, np.uint8)
    black = (0, 0, 0)
    # row 1: circles of growing size (area)
    for x, r in [(60, 8), (150, 15), (260, 25), (400, 38), (570, 50)]:
        cv.circle(img, (x, 70), r, black, -1, cv.LINE_AA)
    # row 2: ellipses of growing elongation (inertia ratio = minor/major axis)
    for x, (a, b) in zip([60, 175, 300, 435, 590], [(30, 30), (36, 26), (42, 21), (50, 14), (60, 9)]):
        cv.ellipse(img, (x, 190), (a, b), 0, 0, 360, black, -1, cv.LINE_AA)
    # row 3: polygons of growing circularity (triangle, square, pentagon, hexagon, octagon)
    for x, k in zip([60, 175, 290, 405, 520], [3, 4, 5, 6, 8]):
        pts = [(x + 34 * math.cos(2 * math.pi * j / k - math.pi / 2), 310 + 34 * math.sin(2 * math.pi * j / k - math.pi / 2))
               for j in range(k)]
        cv.fillPoly(img, [np.round(np.array(pts)).astype(np.int32)], black, cv.LINE_AA)
    # row 4: concave shapes (convexity): star, pac-man, crescent, plus sign
    star = [(60 + (34 if j % 2 == 0 else 15) * math.cos(math.pi * j / 5 - math.pi / 2),
             430 + (34 if j % 2 == 0 else 15) * math.sin(math.pi * j / 5 - math.pi / 2)) for j in range(10)]
    cv.fillPoly(img, [np.round(np.array(star)).astype(np.int32)], black, cv.LINE_AA)
    pacman = np.vstack([[(175, 430)], cv.ellipse2Poly((175, 430), (33, 33), 0, 35, 325, 5)])
    cv.fillPoly(img, [pacman], black, cv.LINE_AA)                                        # pac-man
    cv.circle(img, (290, 430), 33, black, -1, cv.LINE_AA)                               # crescent
    cv.circle(img, (305, 425), 28, (255, 255, 255), -1, cv.LINE_AA)
    cv.rectangle(img, (395, 420), (455, 440), black, -1)                                # plus sign
    cv.rectangle(img, (415, 400), (435, 460), black, -1)
    # right: light circles on a dark panel (blobColor = 255)
    cv.rectangle(img, (680, 120), (820, 500), (40, 40, 40), -1)
    for y, r in [(170, 20), (260, 28), (350, 22), (440, 30)]:
        cv.circle(img, (750, y), r, (255, 255, 255), -1, cv.LINE_AA)
    cvutil_save_data("blobs.png", img)


def pin_shape(size):
    """Outline of a location pin of the given height with its tip at (0, 0), pointing down (y axis down)."""
    r = size * 0.32
    cy = -(size - r)                    # center of the round head
    a = math.asin(r / -cy)              # half-angle of the cone at the tip
    # the outline leaves the tip, touches the head at angle a (right tangent point) and goes over the top
    # of the head to the left tangent point at angle 180 - a
    thetas = np.linspace(a, a - (math.pi + 2 * a), 61)
    pts = [(0.0, 0.0)] + [(r * math.cos(t), cy + r * math.sin(t)) for t in thetas]
    return np.array(pts), r, cy


def draw_pin(img, tip, size, angle=0.0):
    pts, r, cy = pin_shape(size)
    hole = np.array([(0.42 * r * math.cos(t), cy + 0.42 * r * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 40)])
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    rot = lambda p: np.round(np.stack([tip[0] + c * p[:, 0] - s * p[:, 1], tip[1] + s * p[:, 0] + c * p[:, 1]], 1) * 16).astype(np.int32)
    cv.fillPoly(img, [rot(pts)], PIN_RED, cv.LINE_AA, shift=4)
    cv.polylines(img, [rot(pts)], True, PIN_DARK, 1, cv.LINE_AA, shift=4)
    cv.fillPoly(img, [rot(hole)], (255, 255, 255), cv.LINE_AA, shift=4)


def make_map():
    rng = np.random.default_rng(3)
    h, w = 600, 900
    img = np.full((h, w, 3), BG, np.uint8)
    # parks and water
    cv.fillPoly(img, [np.array([[40, 380], [230, 350], [260, 560], [60, 580]])], (200, 230, 200), cv.LINE_AA)
    cv.fillPoly(img, [np.array([[600, 40], [780, 60], [760, 200], [620, 180]])], (200, 230, 200), cv.LINE_AA)
    river = np.array([[0, 250], [150, 230], [300, 280], [450, 260], [600, 300], [750, 280], [900, 320]])
    cv.polylines(img, [river], False, (240, 212, 170), 28, cv.LINE_AA)
    # building blocks
    for _ in range(70):
        x, y = int(rng.integers(0, w - 60)), int(rng.integers(0, h - 40))
        bw, bh = int(rng.integers(20, 60)), int(rng.integers(15, 40))
        cv.rectangle(img, (x, y), (x + bw, y + bh), (222, 224, 226), -1)
        cv.rectangle(img, (x, y), (x + bw, y + bh), (205, 208, 212), 1)
    # streets: a grid of minor roads, two major roads
    for x in range(80, w, 140):
        cv.line(img, (x, 0), (x + 30, h), (200, 200, 200), 12, cv.LINE_AA)
        cv.line(img, (x, 0), (x + 30, h), (255, 255, 255), 9, cv.LINE_AA)
    for y in range(60, h, 120):
        cv.line(img, (0, y), (w, y + 20), (200, 200, 200), 12, cv.LINE_AA)
        cv.line(img, (0, y), (w, y + 20), (255, 255, 255), 9, cv.LINE_AA)
    for p, q in [((0, 560), (900, 90)), ((330, 0), (520, 600))]:
        cv.line(img, p, q, (90, 170, 230), 16, cv.LINE_AA)
        cv.line(img, p, q, (140, 215, 250), 12, cv.LINE_AA)
    # street names and labels (dark text = contour distractors)
    for text, org in [("Main St", (95, 52)), ("River Rd", (420, 330)), ("Park", (110, 470)),
                      ("Oak Ave", (690, 412)), ("Station", (560, 130)), ("Hill St", (240, 175))]:
        cv.putText(img, text, org, cv.FONT_HERSHEY_SIMPLEX, 0.5, (90, 90, 90), 1, cv.LINE_AA)
    # distractors in the same red: POI dots, a square, a flag, a rounded rectangle
    cv.circle(img, (520, 470), 12, PIN_RED, -1, cv.LINE_AA)
    cv.circle(img, (160, 120), 9, PIN_RED, -1, cv.LINE_AA)
    cv.rectangle(img, (790, 470), (814, 494), PIN_RED, -1)
    cv.fillPoly(img, [np.array([[300, 520], [300, 560], [304, 560], [304, 538], [330, 531], [304, 522]])], PIN_RED, cv.LINE_AA)
    cv.ellipse(img, (850, 150), (18, 11), 0, 0, 360, PIN_RED, -1, cv.LINE_AA)
    # the pins: (tip x, tip y, height, rotation)
    pins = [(200, 330, 40, 0), (470, 200, 40, 0), (700, 560, 40, 0),       # same size as the template
            (380, 520, 30, 0), (820, 380, 52, 0), (95, 180, 26, 0),        # scaled
            (620, 420, 40, 35), (260, 110, 46, -60)]                       # rotated (and scaled)
    for x, y, s, a in pins:
        draw_pin(img, (x, y), s, a)
    img = cv.GaussianBlur(img, (3, 3), 0)
    noise = rng.normal(0, 3, img.shape)
    img = np.clip(img.astype(np.float64) + noise, 0, 255).astype(np.uint8)
    cvutil_save_data("map.png", img)

    # template: the pin at the reference size on a plain background, with a 3 px margin
    t = np.full((52, 34, 3), BG, np.uint8)
    draw_pin(t, (17, 46), 40, 0)
    t = cv.GaussianBlur(t, (3, 3), 0)
    cvutil_save_data("pin.png", t)
    print("pins (tip x, tip y, height, angle):", pins)


def make_text_template():
    src = cvutil.load("imageTextN.png")
    x, y, w, h = 183, 21, 6, 10        # the "p" of "complex" in the first line
    cvutil_save_data("text_p.png", src[y:y + h, x:x + w])


def cvutil_save_data(name, img):
    path = os.path.join(cvutil.DATA_DIR, name)
    cv.imwrite(path, img)
    print(f"saved {os.path.relpath(path, cvutil.HERE)}")


if __name__ == "__main__":
    make_video()
    make_blobs()
    make_map()
    make_text_template()
