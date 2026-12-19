"""Task 1.2: colour segmentation of video frames with cv.inRange in the HSV colour space.

Python port of https://docs.opencv.org/4.8.0/da/d97/tutorial_threshold_inRange.html
(colour spaces: https://docs.opencv.org/4.8.0/db/d64/tutorial_js_colorspaces.html).

The source is a video file, an image, or a camera index (e.g. 0). Default: ../data/smarties.avi.

Interactive: as in the tutorial, two windows ("Video Capture", "Object Detection") and six trackbars
Low/High H, S, V; the video loops. Press q or ESC to quit.
Headless: every frame is segmented with the --low/--high range and with a few named colour presets.
For frames 0, middle and last the original, the mask, the masked frame and a map of all presets are saved,
and the area and the number of objects (connected components >= --min-area px) of each colour are printed.
"""
import os

import numpy as np
import cv2 as cv

import cvutil

MAX_VALUE = 255
MAX_VALUE_H = 360 // 2
WINDOW_CAPTURE_NAME = "Video Capture"
WINDOW_DETECTION_NAME = "Object Detection"
LOW_H_NAME, LOW_S_NAME, LOW_V_NAME = "Low H", "Low S", "Low V"
HIGH_H_NAME, HIGH_S_NAME, HIGH_V_NAME = "High H", "High S", "High V"

# Named HSV ranges (OpenCV: H 0..180, S and V 0..255); red wraps around H = 0, so it has two ranges.
PRESETS = [
    ("red",    [((0, 120, 120), (4, 255, 255)), ((165, 120, 120), (180, 255, 255))], (0, 0, 255)),
    ("orange", [((5, 150, 150), (20, 255, 255))], (0, 140, 255)),
    ("green",  [((45, 100, 100), (85, 255, 255))], (0, 200, 0)),
    ("blue",   [((95, 100, 100), (130, 255, 255))], (255, 80, 0)),
    ("brown",  [((0, 80, 20), (180, 255, 110))], (30, 60, 110)),
]


def segment(hsv, ranges):
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in ranges:
        mask |= cv.inRange(hsv, lo, hi)
    return mask


def count_objects(mask, min_area):
    clean = cv.morphologyEx(mask, cv.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _, stats, _ = cv.connectedComponentsWithStats(clean)
    return int(np.sum(stats[1:, cv.CC_STAT_AREA] >= min_area))


def open_source(source):
    """(VideoCapture, path) for a camera index or a video; (None, path) for a still image."""
    if source.isdigit():
        return cv.VideoCapture(int(source)), f"camera{source}"
    path = source if os.path.exists(source) else os.path.join(cvutil.DATA_DIR, source)
    if cv.haveImageReader(path):          # a still image: a "video" of one frame
        return None, path
    return cv.VideoCapture(path), path


def read_frames(source):
    cap, path = open_source(source)
    if cap is None:
        return [cvutil.load(path)], path
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    if not frames:
        raise SystemExit(f"Could not read frames from {path}")
    return frames, path


def headless(args):
    frames, path = read_frames(args.source)
    name = cvutil.stem(path)
    print(f"{name}: {len(frames)} frames {frames[0].shape[1]}x{frames[0].shape[0]}, "
          f"range H {args.low[0]}-{args.high[0]}, S {args.low[1]}-{args.high[1]}, V {args.low[2]}-{args.high[2]}")
    totals = {p[0]: 0 for p in PRESETS}
    samples = sorted({0, len(frames) // 2, len(frames) - 1})
    print(f"{'frame':>5} " + " ".join(f"{p[0]:>14}" for p in PRESETS) + "   (objects / % of frame)")
    for i, frame in enumerate(frames):
        hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
        masks = [segment(hsv, ranges) for _, ranges, _ in PRESETS]
        counts = [count_objects(m, args.min_area) for m in masks]
        for (pname, _, _), c in zip(PRESETS, counts):
            totals[pname] += c
        if i not in samples:
            continue
        cells = [f"{c:>3} / {100.0 * cv.countNonZero(m) / m.size:5.1f}%" for c, m in zip(counts, masks)]
        print(f"{i:>5} " + " ".join(f"{c:>14}" for c in cells))
        frame_threshold = cv.inRange(hsv, tuple(args.low), tuple(args.high))
        cvutil.save(f"task1_2_{name}_f{i:03d}_capture.png", frame)
        cvutil.save(f"task1_2_{name}_f{i:03d}_detection.png", frame_threshold)
        cvutil.save(f"task1_2_{name}_f{i:03d}_masked.png", cv.bitwise_and(frame, frame, mask=frame_threshold))
        seg = np.full(frame.shape, 255, np.uint8)
        for m, (_, _, color) in zip(masks, PRESETS):
            seg[m > 0] = color
        cvutil.save(f"task1_2_{name}_f{i:03d}_presets.png", seg)
    print("mean objects per frame: " + ", ".join(f"{k} {v / len(frames):.2f}" for k, v in totals.items()))


def interactive(args):
    low_H, low_S, low_V = args.low
    high_H, high_S, high_V = args.high

    def on_low_H_thresh_trackbar(val):
        nonlocal low_H
        low_H = min(high_H - 1, val)
        cv.setTrackbarPos(LOW_H_NAME, WINDOW_DETECTION_NAME, low_H)

    def on_high_H_thresh_trackbar(val):
        nonlocal high_H
        high_H = max(val, low_H + 1)
        cv.setTrackbarPos(HIGH_H_NAME, WINDOW_DETECTION_NAME, high_H)

    def on_low_S_thresh_trackbar(val):
        nonlocal low_S
        low_S = min(high_S - 1, val)
        cv.setTrackbarPos(LOW_S_NAME, WINDOW_DETECTION_NAME, low_S)

    def on_high_S_thresh_trackbar(val):
        nonlocal high_S
        high_S = max(val, low_S + 1)
        cv.setTrackbarPos(HIGH_S_NAME, WINDOW_DETECTION_NAME, high_S)

    def on_low_V_thresh_trackbar(val):
        nonlocal low_V
        low_V = min(high_V - 1, val)
        cv.setTrackbarPos(LOW_V_NAME, WINDOW_DETECTION_NAME, low_V)

    def on_high_V_thresh_trackbar(val):
        nonlocal high_V
        high_V = max(val, low_V + 1)
        cv.setTrackbarPos(HIGH_V_NAME, WINDOW_DETECTION_NAME, high_V)

    cap, path = open_source(args.source)
    still = None if cap is not None else cvutil.load(path)
    if cap is not None and not cap.isOpened():
        raise SystemExit(f"Could not open {path}")

    cv.namedWindow(WINDOW_CAPTURE_NAME)
    cv.namedWindow(WINDOW_DETECTION_NAME)
    cv.createTrackbar(LOW_H_NAME, WINDOW_DETECTION_NAME, low_H, MAX_VALUE_H, on_low_H_thresh_trackbar)
    cv.createTrackbar(HIGH_H_NAME, WINDOW_DETECTION_NAME, high_H, MAX_VALUE_H, on_high_H_thresh_trackbar)
    cv.createTrackbar(LOW_S_NAME, WINDOW_DETECTION_NAME, low_S, MAX_VALUE, on_low_S_thresh_trackbar)
    cv.createTrackbar(HIGH_S_NAME, WINDOW_DETECTION_NAME, high_S, MAX_VALUE, on_high_S_thresh_trackbar)
    cv.createTrackbar(LOW_V_NAME, WINDOW_DETECTION_NAME, low_V, MAX_VALUE, on_low_V_thresh_trackbar)
    cv.createTrackbar(HIGH_V_NAME, WINDOW_DETECTION_NAME, high_V, MAX_VALUE, on_high_V_thresh_trackbar)

    delay = 30
    while True:
        if still is not None:
            frame = still
        else:
            ok, frame = cap.read()
            if not ok and not args.source.isdigit():           # end of the video: start again
                cap.set(cv.CAP_PROP_POS_FRAMES, 0)
                ok, frame = cap.read()
            if not ok:
                break
        frame_HSV = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
        frame_threshold = cv.inRange(frame_HSV, (low_H, low_S, low_V), (high_H, high_S, high_V))
        cv.imshow(WINDOW_CAPTURE_NAME, frame)
        cv.imshow(WINDOW_DETECTION_NAME, frame_threshold)
        key = cv.waitKey(delay)
        if key == ord("q") or key == 27:
            cvutil.save("task1_2_last_capture.png", frame)
            cvutil.save("task1_2_last_detection.png", frame_threshold)
            break
    cv.destroyAllWindows()


def main():
    p = cvutil.parser(__doc__, None)
    p.add_argument("source", nargs="?", default="smarties.avi",
                   help="video file, image or camera index (default: ../data/smarties.avi)")
    p.add_argument("--low", type=int, nargs=3, default=[95, 100, 100], metavar=("H", "S", "V"),
                   help="lower HSV bound (default 95 100 100, blue)")
    p.add_argument("--high", type=int, nargs=3, default=[130, 255, 255], metavar=("H", "S", "V"),
                   help="upper HSV bound (default 130 255 255)")
    p.add_argument("--min-area", type=int, default=300, help="smallest object counted, px (default 300)")
    args = p.parse_args()
    if args.headless:
        headless(args)
    else:
        interactive(args)


if __name__ == "__main__":
    main()
