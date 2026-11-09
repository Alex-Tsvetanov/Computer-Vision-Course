"""Task 1.2: opening, closing, morphological gradient, top hat and black hat.

Python port of https://docs.opencv.org/4.8.0/d3/dbe/tutorial_opening_closing_hats.html
"""
import cv2 as cv

import cvutil

MORPH_SIZE = 0
MAX_OPERATOR = 4
MAX_ELEM = 2
MAX_KERNEL_SIZE = 21
TITLE_TRACKBAR_OPERATOR_TYPE = "Operator:\n 0: Opening - 1: Closing  \n 2: Gradient - 3: Top Hat \n 4: Black Hat"
TITLE_TRACKBAR_ELEMENT_TYPE = "Element:\n 0: Rect - 1: Cross - 2: Ellipse"
TITLE_TRACKBAR_KERNEL_SIZE = "Kernel size:\n 2n + 1"
TITLE_WINDOW = "Morphology Transformations Demo"
MORPH_OP_DIC = {0: cv.MORPH_OPEN, 1: cv.MORPH_CLOSE, 2: cv.MORPH_GRADIENT, 3: cv.MORPH_TOPHAT, 4: cv.MORPH_BLACKHAT}
OP_NAMES = ["opening", "closing", "gradient", "tophat", "blackhat"]
ELEMENTS = [cv.MORPH_RECT, cv.MORPH_CROSS, cv.MORPH_ELLIPSE]


def morphology(src, op, elem, size):
    element = cv.getStructuringElement(ELEMENTS[elem], (2 * size + 1, 2 * size + 1), (size, size))
    return cv.morphologyEx(src, MORPH_OP_DIC[op], element)


def main():
    p = cvutil.parser(__doc__, "baboon.jpg")
    p.add_argument("--size", type=int, default=3, help="kernel size n, the element is (2n+1)x(2n+1) (default 3)")
    args = p.parse_args()
    src = cvutil.load(args.image)
    cvutil.save("task1_2_original.png", src)

    for op, name in enumerate(OP_NAMES):
        cvutil.save(f"task1_2_{op}_{name}_rect_n{args.size}.png", morphology(src, op, 0, args.size))

    if args.headless:
        return

    def morphology_operations(val):
        morph_operator = cv.getTrackbarPos(TITLE_TRACKBAR_OPERATOR_TYPE, TITLE_WINDOW)
        morph_size = cv.getTrackbarPos(TITLE_TRACKBAR_KERNEL_SIZE, TITLE_WINDOW)
        morph_elem = cv.getTrackbarPos(TITLE_TRACKBAR_ELEMENT_TYPE, TITLE_WINDOW)
        cv.imshow(TITLE_WINDOW, morphology(src, morph_operator, morph_elem, morph_size))

    cv.namedWindow(TITLE_WINDOW)
    cv.createTrackbar(TITLE_TRACKBAR_OPERATOR_TYPE, TITLE_WINDOW, 0, MAX_OPERATOR, morphology_operations)
    cv.createTrackbar(TITLE_TRACKBAR_ELEMENT_TYPE, TITLE_WINDOW, 0, MAX_ELEM, morphology_operations)
    cv.createTrackbar(TITLE_TRACKBAR_KERNEL_SIZE, TITLE_WINDOW, 0, MAX_KERNEL_SIZE, morphology_operations)
    morphology_operations(0)
    cv.waitKey()
    cv.destroyAllWindows()


if __name__ == "__main__":
    main()
