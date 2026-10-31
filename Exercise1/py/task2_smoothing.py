"""Task 2: smoothing filters - homogeneous (box), Gaussian, median and bilateral.

Python port of https://docs.opencv.org/4.8.0/dc/dd3/tutorial_gausian_median_blur_bilateral_filter.html
plus the 2D convolution (filter2D) example from https://docs.opencv.org/4.8.0/dd/d6a/tutorial_js_filtering.html
"""
import numpy as np
import cv2 as cv

import cvutil

DELAY_CAPTION = 1500
DELAY_BLUR = 100
MAX_KERNEL_LENGTH = 31


def caption(src, text):
    dst = np.zeros(src.shape, src.dtype)
    cv.putText(dst, text, (src.shape[1] // 4, src.shape[0] // 2),
               cv.FONT_HERSHEY_COMPLEX, 1, (255, 255, 255))
    return dst


def run_filter(name, src, apply, window, headless):
    """Apply a filter with growing kernel size, as the tutorial does, and save a few steps."""
    if not headless:
        cv.imshow(window, caption(src, name))
        if cv.waitKey(DELAY_CAPTION) >= 0:
            return False
    for i in range(1, MAX_KERNEL_LENGTH, 2):
        dst = apply(src, i)
        if i in (5, 15, MAX_KERNEL_LENGTH - 2):
            cvutil.save(f"task2_{name.lower().replace(' ', '_')}_k{i}.png", dst)
        if not headless:
            cv.imshow(window, dst)
            if cv.waitKey(DELAY_BLUR) >= 0:
                return False
    return True


def main():
    args = cvutil.parser(__doc__, "lena.jpg").parse_args()
    window = "Smoothing Demo"
    src = cvutil.load(args.image)
    cvutil.save("task2_original.png", src)

    # JS tutorial: 2D convolution with a normalized 5x5 averaging kernel
    kernel = np.ones((5, 5), np.float32) / 25
    cvutil.save("task2_filter2d_k5.png", cv.filter2D(src, -1, kernel))

    filters = [
        ("Homogeneous Blur", lambda s, i: cv.blur(s, (i, i))),
        ("Gaussian Blur", lambda s, i: cv.GaussianBlur(s, (i, i), 0)),
        ("Median Blur", lambda s, i: cv.medianBlur(s, i)),
        ("Bilateral Blur", lambda s, i: cv.bilateralFilter(s, i, i * 2, i / 2)),
    ]
    for name, apply in filters:
        if not run_filter(name, src, apply, window, args.headless):
            break

    if not args.headless:
        cv.imshow(window, caption(src, "Done!"))
        cv.waitKey(DELAY_CAPTION)
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()
