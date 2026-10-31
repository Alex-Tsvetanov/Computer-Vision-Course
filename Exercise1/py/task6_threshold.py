"""Task 6: basic thresholding operations.

Python port of https://docs.opencv.org/4.8.0/db/d8e/tutorial_threshold.html
plus the adaptive and Otsu thresholding from https://docs.opencv.org/4.8.0/d7/dd0/tutorial_js_thresholding.html
"""
import cv2 as cv

import cvutil

MAX_VALUE = 255
MAX_TYPE = 4
MAX_BINARY_VALUE = 255
TYPE_NAMES = ["binary", "binary_inverted", "truncate", "to_zero", "to_zero_inverted"]
WINDOW = "Threshold Demo"
TRACKBAR_TYPE = "Type: \n 0: Binary \n 1: Binary Inverted \n 2: Truncate \n 3: To Zero \n 4: To Zero Inverted"
TRACKBAR_VALUE = "Value"


def main():
    p = cvutil.parser(__doc__, "stuff.jpg")
    p.add_argument("--value", type=int, default=127, help="threshold value (default 127)")
    args = p.parse_args()

    src = cvutil.load(args.image)
    src_gray = cv.cvtColor(src, cv.COLOR_BGR2GRAY)

    for t, name in enumerate(TYPE_NAMES):
        _, dst = cv.threshold(src_gray, args.value, MAX_BINARY_VALUE, t)
        cvutil.save(f"task6_{t}_{name}.png", dst)

    # JS tutorial: adaptive thresholding and Otsu's binarization
    sudoku = cv.cvtColor(cvutil.load("sudoku.png"), cv.COLOR_BGR2GRAY)
    _, fixed = cv.threshold(sudoku, 127, 255, cv.THRESH_BINARY)
    mean = cv.adaptiveThreshold(sudoku, 255, cv.ADAPTIVE_THRESH_MEAN_C, cv.THRESH_BINARY, 11, 2)
    gauss = cv.adaptiveThreshold(sudoku, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY, 11, 2)
    cvutil.save("task6_sudoku_global127.png", fixed)
    cvutil.save("task6_sudoku_adaptive_mean.png", mean)
    cvutil.save("task6_sudoku_adaptive_gaussian.png", gauss)
    otsu_t, otsu = cv.threshold(src_gray, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
    print(f"Otsu threshold for {args.image}: {otsu_t:.0f}")
    cvutil.save("task6_otsu.png", otsu)

    if args.headless:
        return

    def threshold_demo(_):
        threshold_type = cv.getTrackbarPos(TRACKBAR_TYPE, WINDOW)
        threshold_value = cv.getTrackbarPos(TRACKBAR_VALUE, WINDOW)
        _, dst = cv.threshold(src_gray, threshold_value, MAX_BINARY_VALUE, threshold_type)
        cv.imshow(WINDOW, dst)

    cv.namedWindow(WINDOW)
    cv.createTrackbar(TRACKBAR_TYPE, WINDOW, 3, MAX_TYPE, threshold_demo)
    cv.createTrackbar(TRACKBAR_VALUE, WINDOW, 0, MAX_VALUE, threshold_demo)
    threshold_demo(0)
    cv.waitKey()
    cv.destroyAllWindows()


if __name__ == "__main__":
    main()
