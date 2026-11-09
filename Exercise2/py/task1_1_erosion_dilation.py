"""Task 1.1: erosion and dilation.

Python port of https://docs.opencv.org/4.8.0/db/df6/tutorial_erosion_dilatation.html
(the JS tutorial d4/d76/tutorial_js_morphological_ops uses cv.erode/cv.dilate with a 5x5 kernel).
"""
import cv2 as cv

import cvutil

MAX_ELEM = 2
MAX_KERNEL_SIZE = 21
TITLE_TRACKBAR_ELEMENT_SHAPE = "Element:\n 0: Rect \n 1: Cross \n 2: Ellipse"
TITLE_TRACKBAR_KERNEL_SIZE = "Kernel size:\n 2n +1"
TITLE_EROSION_WINDOW = "Erosion Demo"
TITLE_DILATION_WINDOW = "Dilation Demo"
SHAPE_NAMES = ["rect", "cross", "ellipse"]


def morph_shape(val):
    if val == 0:
        return cv.MORPH_RECT
    elif val == 1:
        return cv.MORPH_CROSS
    elif val == 2:
        return cv.MORPH_ELLIPSE


def element(shape, size):
    return cv.getStructuringElement(morph_shape(shape), (2 * size + 1, 2 * size + 1), (size, size))


def main():
    p = cvutil.parser(__doc__, "LinuxLogo.jpg")
    p.add_argument("--size", type=int, default=3, help="kernel size n, the element is (2n+1)x(2n+1) (default 3)")
    args = p.parse_args()
    src = cvutil.load(args.image)
    cvutil.save("task1_1_original.png", src)

    for shape, name in enumerate(SHAPE_NAMES):
        cvutil.save(f"task1_1_erosion_{name}_n{args.size}.png", cv.erode(src, element(shape, args.size)))
        cvutil.save(f"task1_1_dilation_{name}_n{args.size}.png", cv.dilate(src, element(shape, args.size)))

    if args.headless:
        return

    def erosion(val):
        erosion_size = cv.getTrackbarPos(TITLE_TRACKBAR_KERNEL_SIZE, TITLE_EROSION_WINDOW)
        erosion_shape = cv.getTrackbarPos(TITLE_TRACKBAR_ELEMENT_SHAPE, TITLE_EROSION_WINDOW)
        cv.imshow(TITLE_EROSION_WINDOW, cv.erode(src, element(erosion_shape, erosion_size)))

    def dilatation(val):
        dilatation_size = cv.getTrackbarPos(TITLE_TRACKBAR_KERNEL_SIZE, TITLE_DILATION_WINDOW)
        dilation_shape = cv.getTrackbarPos(TITLE_TRACKBAR_ELEMENT_SHAPE, TITLE_DILATION_WINDOW)
        cv.imshow(TITLE_DILATION_WINDOW, cv.dilate(src, element(dilation_shape, dilatation_size)))

    cv.namedWindow(TITLE_EROSION_WINDOW)
    cv.createTrackbar(TITLE_TRACKBAR_ELEMENT_SHAPE, TITLE_EROSION_WINDOW, 0, MAX_ELEM, erosion)
    cv.createTrackbar(TITLE_TRACKBAR_KERNEL_SIZE, TITLE_EROSION_WINDOW, 0, MAX_KERNEL_SIZE, erosion)
    cv.namedWindow(TITLE_DILATION_WINDOW)
    cv.createTrackbar(TITLE_TRACKBAR_ELEMENT_SHAPE, TITLE_DILATION_WINDOW, 0, MAX_ELEM, dilatation)
    cv.createTrackbar(TITLE_TRACKBAR_KERNEL_SIZE, TITLE_DILATION_WINDOW, 0, MAX_KERNEL_SIZE, dilatation)
    erosion(0)
    dilatation(0)
    cv.waitKey()
    cv.destroyAllWindows()


if __name__ == "__main__":
    main()
