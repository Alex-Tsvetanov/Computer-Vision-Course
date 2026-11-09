"""Task 2.4: area and perimeter of contours (image moments).

Python port of https://docs.opencv.org/4.8.0/d0/d49/tutorial_moments.html
"""
import random as rng

import numpy as np
import cv2 as cv

import cvutil

MAX_THRESH = 255
SOURCE_WINDOW = "Source"
TRACKBAR = "Canny thresh:"

rng.seed(12345)


def moments(src_gray, threshold, verbose):
    # Detect edges using Canny
    canny_output = cv.Canny(src_gray, threshold, threshold * 2)
    # Find contours
    contours, _ = cv.findContours(canny_output, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)

    # Get the moments
    mu = [None] * len(contours)
    for i in range(len(contours)):
        mu[i] = cv.moments(contours[i])

    # Get the mass centers (add 1e-5 to avoid division by zero)
    mc = [None] * len(mu)
    for i in range(len(contours)):
        mc[i] = (mu[i]["m10"] / (mu[i]["m00"] + 1e-5), mu[i]["m01"] / (mu[i]["m00"] + 1e-5))

    # Draw contours
    drawing = np.zeros((canny_output.shape[0], canny_output.shape[1], 3), dtype=np.uint8)
    for i in range(len(contours)):
        color = (rng.randint(0, 256), rng.randint(0, 256), rng.randint(0, 256))
        cv.drawContours(drawing, contours, i, color, 2)
        cv.circle(drawing, (int(mc[i][0]), int(mc[i][1])), 4, color, -1)

    # Calculate the area with the moments 00 and compare with the result of the OpenCV function
    rows = []
    for i in range(len(contours)):
        row = (i, mu[i]["m00"], cv.contourArea(contours[i]), cv.arcLength(contours[i], True))
        rows.append(row)
        if verbose:
            print(" * Contour[%d] - Area (M_00) = %.2f - Area OpenCV: %.2f - Length: %.2f" % row)
    return drawing, rows


def main():
    p = cvutil.parser(__doc__, "stuff.jpg")
    p.add_argument("--thresh", type=int, default=100, help="Canny low threshold (default 100)")
    args = p.parse_args()

    src = cvutil.load(args.image)
    # Convert image to gray and blur it
    src_gray = cv.cvtColor(src, cv.COLOR_BGR2GRAY)
    src_gray = cv.blur(src_gray, (3, 3))
    cvutil.show(SOURCE_WINDOW, src, "task2_4_source.png", args.headless)

    drawing, rows = moments(src_gray, args.thresh, verbose=True)
    with open(cvutil.save_path("task2_4_moments.csv"), "w") as f:
        f.write("contour,area_m00,area_contourArea,length\n")
        for row in rows:
            f.write("%d,%.2f,%.2f,%.2f\n" % row)
    print("saved output/task2_4_moments.csv")
    cvutil.show("Contours", drawing, "task2_4_moments.png", args.headless)
    if args.headless:
        return

    def thresh_callback(val):
        cv.imshow("Contours", moments(src_gray, val, verbose=True)[0])

    cv.createTrackbar(TRACKBAR, SOURCE_WINDOW, args.thresh, MAX_THRESH, thresh_callback)
    cv.waitKey()
    cv.destroyAllWindows()


if __name__ == "__main__":
    main()
