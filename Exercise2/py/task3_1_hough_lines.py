"""Task 3.1: line detection with the standard and the probabilistic Hough transform.

Python port of https://docs.opencv.org/4.8.0/d9/db0/tutorial_hough_lines.html
(the JS tutorial d3/de6/tutorial_js_houghlines uses the same HoughLines / HoughLinesP calls).
"""
import math

import numpy as np
import cv2 as cv

import cvutil


def main():
    args = cvutil.parser(__doc__, "sudoku.png").parse_args()

    # Loads an image
    src = cvutil.load(args.image, cv.IMREAD_GRAYSCALE)

    # Edge detection
    dst = cv.Canny(src, 50, 200, None, 3)

    # Copy edges to the images that will display the results in BGR
    cdst = cv.cvtColor(dst, cv.COLOR_GRAY2BGR)
    cdstP = np.copy(cdst)

    # Standard Hough Line Transform
    lines = cv.HoughLines(dst, 1, np.pi / 180, 150, None, 0, 0)
    if lines is not None:
        for i in range(0, len(lines)):
            rho = lines[i][0][0]
            theta = lines[i][0][1]
            a = math.cos(theta)
            b = math.sin(theta)
            x0 = a * rho
            y0 = b * rho
            pt1 = (int(round(x0 + 1000 * (-b))), int(round(y0 + 1000 * (a))))
            pt2 = (int(round(x0 - 1000 * (-b))), int(round(y0 - 1000 * (a))))
            cv.line(cdst, pt1, pt2, (0, 0, 255), 3, cv.LINE_AA)

    # Probabilistic Line Transform
    linesP = cv.HoughLinesP(dst, 1, np.pi / 180, 50, None, 50, 10)
    if linesP is not None:
        for i in range(0, len(linesP)):
            l = linesP[i][0]
            cv.line(cdstP, (int(l[0]), int(l[1])), (int(l[2]), int(l[3])), (0, 0, 255), 3, cv.LINE_AA)

    print(f"HoughLines: {0 if lines is None else len(lines)} lines, "
          f"HoughLinesP: {0 if linesP is None else len(linesP)} segments")

    cvutil.show("Source", src, "task3_1_source.png", args.headless)
    cvutil.show("Detected Lines (in red) - Standard Hough Line Transform", cdst, "task3_1_hough_lines.png", args.headless)
    cvutil.show("Detected Lines (in red) - Probabilistic Line Transform", cdstP, "task3_1_hough_lines_p.png", args.headless)
    if not args.headless:
        cv.waitKey()
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()
