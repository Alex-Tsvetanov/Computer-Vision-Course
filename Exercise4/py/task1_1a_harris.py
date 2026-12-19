"""Task 1.1a: Harris corner detector.

Python port of https://docs.opencv.org/4.8.0/d4/d7d/tutorial_harris_detector.html
cornerHarris(blockSize 2, apertureSize 3, k 0.04), normalized to 0..255; every pixel whose
response is above the threshold is a corner and gets a circle.
"""
import numpy as np
import cv2 as cv

import cvutil

SOURCE_WINDOW = "Source image"
CORNERS_WINDOW = "Corners detected"
MAX_THRESH = 255
BLOCK_SIZE = 2
APERTURE_SIZE = 3
K = 0.04


def harris(src, src_gray, thresh):
    dst = cv.cornerHarris(src_gray, BLOCK_SIZE, APERTURE_SIZE, K)
    dst_norm = np.empty(dst.shape, dtype=np.float32)
    cv.normalize(dst, dst_norm, alpha=0, beta=255, norm_type=cv.NORM_MINMAX)
    dst_norm_scaled = cv.convertScaleAbs(dst_norm)

    # the tutorial loops over every pixel: if int(dst_norm[i, j]) > thresh, draw a circle
    corners = np.argwhere(dst_norm.astype(np.int32) > thresh)
    on_src = src.copy()
    for i, j in corners:
        cv.circle(dst_norm_scaled, (int(j), int(i)), 5, 0, 2)
        cv.circle(on_src, (int(j), int(i)), 5, (0, 0, 255), 2)
    return dst_norm_scaled, on_src, len(corners)


def main():
    p = cvutil.parser(__doc__, "building.jpg")
    p.add_argument("--thresh", type=int, default=200, help="threshold on the normalized response (default 200)")
    args = p.parse_args()

    src = cvutil.load(args.image)
    src_gray = cv.cvtColor(src, cv.COLOR_BGR2GRAY)
    response, on_src, n = harris(src, src_gray, args.thresh)
    print(f"{cvutil.stem(args.image)}: {n} Harris corners above {args.thresh}")
    cvutil.save("task1_1a_harris_response.png", response)
    cvutil.save("task1_1a_harris_corners.png", on_src)
    if args.headless:
        return

    def corner_harris_demo(val):
        response, on_src, n = harris(src, src_gray, val)
        cv.imshow(CORNERS_WINDOW, response)
        cv.imshow("Corners on the image", on_src)

    cv.namedWindow(SOURCE_WINDOW)
    cv.createTrackbar("Threshold: ", SOURCE_WINDOW, args.thresh, MAX_THRESH, corner_harris_demo)
    cv.imshow(SOURCE_WINDOW, src)
    corner_harris_demo(args.thresh)
    cv.waitKey()
    cv.destroyAllWindows()


if __name__ == "__main__":
    main()
