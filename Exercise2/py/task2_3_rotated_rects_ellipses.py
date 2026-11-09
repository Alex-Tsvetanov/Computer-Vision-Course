"""Task 2.3: rotated bounding rectangles and fitted ellipses of contours.

Python port of https://docs.opencv.org/4.8.0/de/d62/tutorial_bounding_rotated_ellipses.html
"""
import random as rng

import numpy as np
import cv2 as cv

import cvutil

MAX_THRESH = 255
SOURCE_WINDOW = "Source"
TRACKBAR = "Canny Thresh:"

rng.seed(12345)


def rotated_shapes(src_gray, threshold):
    canny_output = cv.Canny(src_gray, threshold, threshold * 2)
    contours, _ = cv.findContours(canny_output, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)

    # Find the rotated rectangles and ellipses for each contour
    min_rect = [None] * len(contours)
    min_ellipse = [None] * len(contours)
    for i, c in enumerate(contours):
        min_rect[i] = cv.minAreaRect(c)
        if c.shape[0] > 5:
            min_ellipse[i] = cv.fitEllipse(c)

    # Draw contours + rotated rects + ellipses
    drawing = np.zeros((canny_output.shape[0], canny_output.shape[1], 3), dtype=np.uint8)
    for i, c in enumerate(contours):
        color = (rng.randint(0, 256), rng.randint(0, 256), rng.randint(0, 256))
        # contour
        cv.drawContours(drawing, contours, i, color)
        # ellipse
        if c.shape[0] > 5:
            cv.ellipse(drawing, min_ellipse[i], color, 2)
        # rotated rectangle
        box = cv.boxPoints(min_rect[i])
        box = np.intp(box)  # np.intp: Integer used for indexing (same as C ssize_t; normally either int32 or int64)
        cv.drawContours(drawing, [box], 0, color)
    return drawing, len(contours)


def main():
    p = cvutil.parser(__doc__, "stuff.jpg")
    p.add_argument("--thresh", type=int, default=100, help="Canny low threshold (default 100)")
    args = p.parse_args()

    src = cvutil.load(args.image)
    # Convert image to gray and blur it
    src_gray = cv.cvtColor(src, cv.COLOR_BGR2GRAY)
    src_gray = cv.blur(src_gray, (3, 3))
    cvutil.show(SOURCE_WINDOW, src, "task2_3_source.png", args.headless)

    drawing, n = rotated_shapes(src_gray, args.thresh)
    print(f"Canny threshold {args.thresh}: {n} contours")
    cvutil.show("Contours", drawing, "task2_3_rotated_rects_ellipses.png", args.headless)
    if args.headless:
        return

    def thresh_callback(val):
        cv.imshow("Contours", rotated_shapes(src_gray, val)[0])

    cv.createTrackbar(TRACKBAR, SOURCE_WINDOW, args.thresh, MAX_THRESH, thresh_callback)
    cv.waitKey()
    cv.destroyAllWindows()


if __name__ == "__main__":
    main()
