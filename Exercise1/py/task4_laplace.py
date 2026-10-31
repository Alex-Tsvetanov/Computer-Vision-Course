"""Task 4: edge detection with the Laplace operator.

Python port of https://docs.opencv.org/4.8.0/d5/db5/tutorial_laplace_operator.html
"""
import cv2 as cv

import cvutil


def main():
    args = cvutil.parser(__doc__, "lena.jpg").parse_args()

    ddepth = cv.CV_16S
    kernel_size = 3
    window = "Laplace Demo"

    src = cvutil.load(args.image)
    src = cv.GaussianBlur(src, (3, 3), 0)
    src_gray = cv.cvtColor(src, cv.COLOR_BGR2GRAY)

    dst = cv.Laplacian(src_gray, ddepth, ksize=kernel_size)
    abs_dst = cv.convertScaleAbs(dst)

    cvutil.show(window, abs_dst, "task4_laplace.png", args.headless)
    if not args.headless:
        cv.waitKey(0)
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()
