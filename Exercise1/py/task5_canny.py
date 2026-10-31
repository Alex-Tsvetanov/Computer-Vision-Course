"""Task 5: edge detection with the Canny detector.

Python port of https://docs.opencv.org/4.8.0/da/d5c/tutorial_canny_detector.html
(the JS tutorial d7/de1/tutorial_js_canny calls cv.Canny(src, dst, 50, 100, 3, false)).
"""
import cv2 as cv

import cvutil

MAX_LOW_THRESHOLD = 100
RATIO = 3
KERNEL_SIZE = 3
WINDOW = "Edge Map"


def canny_threshold(src, src_gray, low_threshold):
    img_blur = cv.blur(src_gray, (3, 3))
    detected_edges = cv.Canny(img_blur, low_threshold, low_threshold * RATIO, KERNEL_SIZE)
    mask = detected_edges != 0
    return src * (mask[:, :, None].astype(src.dtype))


def main():
    p = cvutil.parser(__doc__, "lena.jpg")
    p.add_argument("--low", type=int, default=50, help="initial low threshold (default 50)")
    args = p.parse_args()

    src = cvutil.load(args.image)
    src_gray = cv.cvtColor(src, cv.COLOR_BGR2GRAY)

    for low in (20, args.low, 80):
        dst = canny_threshold(src, src_gray, low)
        cvutil.save(f"task5_canny_low{low}.png", dst)
    cvutil.save("task5_canny_js_50_100.png", cv.Canny(src_gray, 50, 100, apertureSize=3, L2gradient=False))

    if args.headless:
        return

    def on_trackbar(val):
        cv.imshow(WINDOW, canny_threshold(src, src_gray, val))

    cv.namedWindow(WINDOW)
    cv.createTrackbar("Min Threshold:", WINDOW, args.low, MAX_LOW_THRESHOLD, on_trackbar)
    on_trackbar(args.low)
    cv.waitKey(0)
    cv.destroyAllWindows()


if __name__ == "__main__":
    main()
