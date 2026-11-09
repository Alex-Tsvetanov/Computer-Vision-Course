"""Task 1.4: extract horizontal and vertical lines with morphological operations.

Python port of https://docs.opencv.org/4.8.0/dd/dd7/tutorial_morph_lines_detection.html
On a music sheet the horizontal lines are the staff and the vertical ones are the notes.
"""
import numpy as np
import cv2 as cv

import cvutil


def main():
    args = cvutil.parser(__doc__, "notes.png").parse_args()

    src = cvutil.load(args.image)
    cvutil.show("src", src, "task1_4_src.png", args.headless)

    # Transform source image to gray if it is not already
    if len(src.shape) != 2:
        gray = cv.cvtColor(src, cv.COLOR_BGR2GRAY)
    else:
        gray = src
    cvutil.show("gray", gray, "task1_4_gray.png", args.headless)

    # Apply adaptiveThreshold at the bitwise_not of gray, notice the ~ symbol
    gray = cv.bitwise_not(gray)
    bw = cv.adaptiveThreshold(gray, 255, cv.ADAPTIVE_THRESH_MEAN_C, cv.THRESH_BINARY, 15, -2)
    cvutil.show("binary", bw, "task1_4_binary.png", args.headless)

    horizontal = np.copy(bw)
    vertical = np.copy(bw)

    # Specify size on horizontal axis and create a structure element for extracting horizontal lines
    cols = horizontal.shape[1]
    horizontal_size = cols // 30
    horizontal_structure = cv.getStructuringElement(cv.MORPH_RECT, (horizontal_size, 1))
    horizontal = cv.erode(horizontal, horizontal_structure)
    horizontal = cv.dilate(horizontal, horizontal_structure)
    cvutil.show("horizontal", horizontal, "task1_4_horizontal.png", args.headless)

    # Specify size on vertical axis and create a structure element for extracting vertical lines
    rows = vertical.shape[0]
    vertical_size = rows // 30
    vertical_structure = cv.getStructuringElement(cv.MORPH_RECT, (1, vertical_size))
    vertical = cv.erode(vertical, vertical_structure)
    vertical = cv.dilate(vertical, vertical_structure)
    cvutil.show("vertical", vertical, "task1_4_vertical.png", args.headless)

    # Inverse vertical image
    vertical = cv.bitwise_not(vertical)
    cvutil.show("vertical_bit", vertical, "task1_4_vertical_bit.png", args.headless)

    # Extract edges and smooth image according to the logic:
    # 1. extract edges  2. dilate(edges)  3. src.copyTo(smooth)  4. blur smooth img  5. smooth.copyTo(src, edges)
    edges = cv.adaptiveThreshold(vertical, 255, cv.ADAPTIVE_THRESH_MEAN_C, cv.THRESH_BINARY, 3, -2)
    cvutil.show("edges", edges, "task1_4_edges.png", args.headless)
    kernel = np.ones((2, 2), np.uint8)
    edges = cv.dilate(edges, kernel)
    cvutil.show("dilate", edges, "task1_4_dilate.png", args.headless)
    smooth = np.copy(vertical)
    smooth = cv.blur(smooth, (2, 2))
    (rows, cols) = np.where(edges != 0)
    vertical[rows, cols] = smooth[rows, cols]
    cvutil.show("smooth - final", vertical, "task1_4_smooth_final.png", args.headless)

    if not args.headless:
        cv.waitKey(0)
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()
