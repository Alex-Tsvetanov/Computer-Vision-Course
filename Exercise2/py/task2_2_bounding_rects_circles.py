"""Task 2.2: bounding rectangles and enclosing circles of contours.

Python port of https://docs.opencv.org/4.8.0/da/d0c/tutorial_bounding_rects_circles.html
(the JS tutorial dc/dcf/tutorial_js_contour_features shows the same boundingRect / minEnclosingCircle calls).
"""
import random as rng

import numpy as np
import cv2 as cv

import cvutil

MAX_THRESH = 255
SOURCE_WINDOW = "Source"
TRACKBAR = "Canny thresh:"

rng.seed(12345)


def bounding_shapes(src_gray, threshold):
    canny_output = cv.Canny(src_gray, threshold, threshold * 2)
    contours, _ = cv.findContours(canny_output, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)

    # Approximate contours to polygons + get bounding rects and circles
    contours_poly = [None] * len(contours)
    bound_rect = [None] * len(contours)
    centers = [None] * len(contours)
    radius = [None] * len(contours)
    for i, c in enumerate(contours):
        contours_poly[i] = cv.approxPolyDP(c, 3, True)
        bound_rect[i] = cv.boundingRect(contours_poly[i])
        centers[i], radius[i] = cv.minEnclosingCircle(contours_poly[i])

    # Draw polygonal contour + bounding rects + circles
    drawing = np.zeros((canny_output.shape[0], canny_output.shape[1], 3), dtype=np.uint8)
    for i in range(len(contours)):
        color = (rng.randint(0, 256), rng.randint(0, 256), rng.randint(0, 256))
        cv.drawContours(drawing, contours_poly, i, color)
        cv.rectangle(drawing, (int(bound_rect[i][0]), int(bound_rect[i][1])),
                     (int(bound_rect[i][0] + bound_rect[i][2]), int(bound_rect[i][1] + bound_rect[i][3])), color, 2)
        cv.circle(drawing, (int(centers[i][0]), int(centers[i][1])), int(radius[i]), color, 2)
    return drawing, len(contours)


def main():
    p = cvutil.parser(__doc__, "stuff.jpg")
    p.add_argument("--thresh", type=int, default=100, help="Canny low threshold (default 100)")
    args = p.parse_args()

    src = cvutil.load(args.image)
    # Convert image to gray and blur it
    src_gray = cv.cvtColor(src, cv.COLOR_BGR2GRAY)
    src_gray = cv.blur(src_gray, (3, 3))
    cvutil.show(SOURCE_WINDOW, src, "task2_2_source.png", args.headless)

    drawing, n = bounding_shapes(src_gray, args.thresh)
    print(f"Canny threshold {args.thresh}: {n} contours")
    cvutil.show("Contours", drawing, "task2_2_bounding_rects_circles.png", args.headless)
    if args.headless:
        return

    def thresh_callback(val):
        cv.imshow("Contours", bounding_shapes(src_gray, val)[0])

    cv.createTrackbar(TRACKBAR, SOURCE_WINDOW, args.thresh, MAX_THRESH, thresh_callback)
    cv.waitKey()
    cv.destroyAllWindows()


if __name__ == "__main__":
    main()
