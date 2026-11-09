"""Task 1.3: the Hit-or-Miss transform.

Python port of https://docs.opencv.org/4.8.0/db/d06/tutorial_hitOrMiss.html
Kernel values: 1 = must be foreground, -1 = must be background, 0 = don't care.
This kernel finds background pixels whose 4 neighbours (up, down, left, right) are all foreground.
"""
import numpy as np
import cv2 as cv

import cvutil

RATE = 50


def main():
    args = cvutil.parser(__doc__, None).parse_args()  # the input is built in code, no image is loaded

    input_image = np.array((
        [0, 0, 0, 0, 0, 0, 0, 0],
        [0, 255, 255, 255, 0, 0, 0, 255],
        [0, 255, 255, 255, 0, 0, 0, 0],
        [0, 255, 255, 255, 0, 255, 0, 0],
        [0, 0, 255, 0, 0, 0, 0, 0],
        [0, 0, 255, 0, 0, 255, 255, 0],
        [0, 255, 0, 255, 0, 0, 255, 0],
        [0, 255, 255, 255, 0, 0, 0, 0]), dtype="uint8")

    kernel = np.array((
        [0, 1, 0],
        [1, -1, 1],
        [0, 1, 0]), dtype="int")

    output_image = cv.morphologyEx(input_image, cv.MORPH_HITMISS, kernel)
    hits = [(int(x), int(y)) for y, x in zip(*np.nonzero(output_image))]
    print(f"Hit-or-Miss matches (x, y): {hits}")

    kernel = (kernel + 1) * 127
    kernel = np.uint8(kernel)
    kernel = cv.resize(kernel, None, fx=RATE, fy=RATE, interpolation=cv.INTER_NEAREST)
    input_image = cv.resize(input_image, None, fx=RATE, fy=RATE, interpolation=cv.INTER_NEAREST)
    output_image = cv.resize(output_image, None, fx=RATE, fy=RATE, interpolation=cv.INTER_NEAREST)

    cvutil.show("kernel", kernel, "task1_3_kernel.png", args.headless)
    cvutil.show("Original", input_image, "task1_3_input.png", args.headless)
    cvutil.show("Hit or Miss", output_image, "task1_3_hit_or_miss.png", args.headless)
    if not args.headless:
        cv.moveWindow("kernel", 0, 0)
        cv.moveWindow("Original", 0, 200)
        cv.moveWindow("Hit or Miss", 500, 200)
        cv.waitKey(0)
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()
