"""Task 1.3: blob detection with cv.SimpleBlobDetector, filtering by colour, area, circularity,
convexity and inertia.

Following https://learnopencv.com/blob-detection-using-opencv-python-c/ .
The default image ../data/blobs.png (made by make_data.py) has one row of shapes per filter:
circles of growing size (area), ellipses of growing elongation (inertia), polygons with 3..8 corners
(circularity), concave shapes (convexity), and light circles on a dark panel (colour).

Headless: runs a list of experiments, each switching on one filter, and saves one image per experiment.
Interactive: one window with a trackbar per filter (0 = filter off), the keypoints are redrawn live.
"""
import numpy as np
import cv2 as cv

import cvutil


def base_params():
    """Every filter off except a broad area range (which drops specks and the large dark panel)."""
    params = cv.SimpleBlobDetector_Params()
    params.minThreshold = 10
    params.maxThreshold = 200
    params.filterByColor = False
    params.filterByArea = True
    params.minArea = 100
    params.maxArea = 20000
    params.filterByCircularity = False
    params.filterByConvexity = False
    params.filterByInertia = False
    return params


def learnopencv_params():
    """The parameters from the learnopencv article."""
    params = cv.SimpleBlobDetector_Params()
    params.minThreshold = 10
    params.maxThreshold = 200
    params.filterByArea = True
    params.minArea = 1500
    params.filterByCircularity = True
    params.minCircularity = 0.1
    params.filterByConvexity = True
    params.minConvexity = 0.87
    params.filterByInertia = True
    params.minInertiaRatio = 0.01
    return params


def experiments():
    out = [("default", "default parameters", cv.SimpleBlobDetector_Params()),
           ("learnopencv", "learnopencv: area>1500 circ>0.1 conv>0.87 inertia>0.01", learnopencv_params()),
           ("none", "area 100..20000 only", base_params())]
    p = base_params()
    p.minArea = 1500
    out.append(("area", "area 1500..20000", p))
    p = base_params()
    p.filterByCircularity, p.minCircularity = True, 0.8
    out.append(("circularity", "circularity >= 0.8", p))
    p = base_params()
    p.filterByConvexity, p.minConvexity = True, 0.95
    out.append(("convexity", "convexity >= 0.95", p))
    p = base_params()
    p.filterByConvexity, p.minConvexity, p.maxConvexity = True, 0.01, 0.95
    out.append(("concave", "convexity < 0.95", p))
    p = base_params()
    p.filterByInertia, p.minInertiaRatio = True, 0.5
    out.append(("inertia", "inertia ratio >= 0.5", p))
    p = base_params()
    p.filterByColor, p.blobColor = True, 0
    out.append(("dark", "color = 0 (dark blobs)", p))
    p = base_params()
    p.filterByColor, p.blobColor = True, 255
    out.append(("light", "color = 255 (light blobs)", p))
    return out


def detect_and_draw(im, params, title):
    detector = cv.SimpleBlobDetector_create(params)
    keypoints = detector.detect(im)
    # Draw detected blobs as red circles.
    # cv.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS ensures the size of the circle corresponds to the size of blob
    im_with_keypoints = cv.drawKeypoints(im, keypoints, np.array([]), (0, 0, 255),
                                         cv.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    cvutil.put_label(im_with_keypoints, f"{title}: {len(keypoints)} blobs", (10, im.shape[0] - 10), 0.6, (0, 0, 255))
    return keypoints, im_with_keypoints


def main():
    p = cvutil.parser(__doc__, "blobs.png")
    args = p.parse_args()
    im = cvutil.load(args.image)
    name = cvutil.stem(args.image)

    for i, (key, title, params) in enumerate(experiments()):
        keypoints, out = detect_and_draw(im, params, title)
        pts = " ".join(f"({k.pt[0]:.0f},{k.pt[1]:.0f})" for k in sorted(keypoints, key=lambda k: (round(k.pt[1]), k.pt[0])))
        print(f"{key:>12}: {len(keypoints):2d} blobs  {pts}")
        cvutil.save(f"task1_3_{name}_{i}_{key}.png", out)

    if args.headless:
        return

    window = "Blob detection"
    cv.namedWindow(window)
    bars = [("Min area", 1500, 10000), ("Min circularity %", 0, 100), ("Min convexity %", 0, 100),
            ("Min inertia %", 0, 100), ("Color 0 off 1 dark 2 light", 0, 2)]

    def update(_):
        params = base_params()
        params.minArea = max(cv.getTrackbarPos("Min area", window), 1)
        circ, conv, inertia, color = (cv.getTrackbarPos(b[0], window) for b in bars[1:])
        params.filterByCircularity, params.minCircularity = circ > 0, circ / 100
        params.filterByConvexity, params.minConvexity = conv > 0, conv / 100
        params.filterByInertia, params.minInertiaRatio = inertia > 0, inertia / 100
        params.filterByColor, params.blobColor = color > 0, 0 if color == 1 else 255
        _, out = detect_and_draw(im, params, "trackbars")
        cv.imshow(window, out)

    for label, value, maximum in bars:
        cv.createTrackbar(label, window, value, maximum, update)
    update(0)
    cv.waitKey(0)
    cv.destroyAllWindows()


if __name__ == "__main__":
    main()
