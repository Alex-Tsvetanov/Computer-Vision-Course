"""Task 3.2: circle detection with the Hough transform.

Python port of https://docs.opencv.org/4.8.0/d4/d70/tutorial_hough_circle.html
(the JS tutorial d3/de5/tutorial_js_houghcircles uses the same cv.HoughCircles call).
"""
import numpy as np
import cv2 as cv

import cvutil


def main():
    args = cvutil.parser(__doc__, "smarties.png").parse_args()

    # Loads an image
    src = cvutil.load(args.image, cv.IMREAD_COLOR)
    gray = cv.cvtColor(src, cv.COLOR_BGR2GRAY)
    gray = cv.medianBlur(gray, 5)

    rows = gray.shape[0]
    circles = cv.HoughCircles(gray, cv.HOUGH_GRADIENT, 1, rows / 8,
                              param1=100, param2=30, minRadius=1, maxRadius=30)

    if circles is not None:
        circles = np.uint16(np.around(circles))
        for i in circles[0, :]:
            center = (int(i[0]), int(i[1]))
            # circle center
            cv.circle(src, center, 1, (0, 100, 100), 3)
            # circle outline
            radius = int(i[2])
            cv.circle(src, center, radius, (255, 0, 255), 3)

    print(f"HoughCircles: {0 if circles is None else circles.shape[1]} circles")
    cvutil.show("detected circles", src, "task3_2_hough_circles.png", args.headless)
    if not args.headless:
        cv.waitKey(0)
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()
