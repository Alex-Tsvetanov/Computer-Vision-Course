"""Task 2.1: find contours in an image.

Python port of https://docs.opencv.org/4.8.0/df/d0d/tutorial_find_contours.html
(the JS tutorial d5/daa/tutorial_js_contours_begin thresholds the image and draws the contours the same way).
"""
import random as rng

import numpy as np
import cv2 as cv

import cvutil

MAX_THRESH = 255
SOURCE_WINDOW = "Source"
TRACKBAR = "Canny thresh:"

rng.seed(12345)


def find_contours(src_gray, threshold):
    # Detect edges using Canny
    canny_output = cv.Canny(src_gray, threshold, threshold * 2)
    # Find contours
    contours, hierarchy = cv.findContours(canny_output, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)
    # Draw contours
    drawing = np.zeros((canny_output.shape[0], canny_output.shape[1], 3), dtype=np.uint8)
    for i in range(len(contours)):
        color = (rng.randint(0, 256), rng.randint(0, 256), rng.randint(0, 256))
        cv.drawContours(drawing, contours, i, color, 2, cv.LINE_8, hierarchy, 0)
    return drawing, len(contours)


def main():
    p = cvutil.parser(__doc__, "HappyFish.jpg")
    p.add_argument("--thresh", type=int, default=100, help="Canny low threshold (default 100)")
    args = p.parse_args()

    src = cvutil.load(args.image)
    # Convert image to gray and blur it
    src_gray = cv.cvtColor(src, cv.COLOR_BGR2GRAY)
    src_gray = cv.blur(src_gray, (3, 3))
    cvutil.show(SOURCE_WINDOW, src, "task2_1_source.png", args.headless)

    drawing, n = find_contours(src_gray, args.thresh)
    print(f"Canny threshold {args.thresh}: {n} contours")
    cvutil.show("Contours", drawing, "task2_1_contours.png", args.headless)
    if args.headless:
        return

    def thresh_callback(val):
        cv.imshow("Contours", find_contours(src_gray, val)[0])

    cv.createTrackbar(TRACKBAR, SOURCE_WINDOW, args.thresh, MAX_THRESH, thresh_callback)
    cv.waitKey()
    cv.destroyAllWindows()


if __name__ == "__main__":
    main()
