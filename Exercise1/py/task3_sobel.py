"""Task 3: edge detection with the Sobel operator.

Python port of https://docs.opencv.org/4.8.0/d2/d2c/tutorial_sobel_derivatives.html
plus the Sobel x/y and CV_8U vs CV_64F comparison from https://docs.opencv.org/4.8.0/da/d85/tutorial_js_gradients.html
"""
import numpy as np
import cv2 as cv

import cvutil


def main():
    p = cvutil.parser(__doc__, "lena.jpg")
    p.add_argument("--ksize", type=int, default=3, help="Sobel kernel size, -1 = Scharr (default 3)")
    p.add_argument("--scale", type=int, default=1)
    p.add_argument("--delta", type=int, default=0)
    args = p.parse_args()

    window = "Sobel Demo - Simple Edge Detector"
    ddepth = cv.CV_16S

    src = cvutil.load(args.image)
    src = cv.GaussianBlur(src, (3, 3), 0)
    gray = cv.cvtColor(src, cv.COLOR_BGR2GRAY)

    grad_x = cv.Sobel(gray, ddepth, 1, 0, ksize=args.ksize, scale=args.scale,
                      delta=args.delta, borderType=cv.BORDER_DEFAULT)
    grad_y = cv.Sobel(gray, ddepth, 0, 1, ksize=args.ksize, scale=args.scale,
                      delta=args.delta, borderType=cv.BORDER_DEFAULT)

    abs_grad_x = cv.convertScaleAbs(grad_x)
    abs_grad_y = cv.convertScaleAbs(grad_y)
    grad = cv.addWeighted(abs_grad_x, 0.5, abs_grad_y, 0.5, 0)

    cvutil.save("task3_sobel_x.png", abs_grad_x)
    cvutil.save("task3_sobel_y.png", abs_grad_y)
    cvutil.show(window, grad, "task3_sobel.png", args.headless)

    # JS tutorial: why the output depth matters. With CV_8U the negative
    # (white-to-black) slopes are clipped to 0 and those edges disappear.
    box = np.zeros((200, 200), np.uint8)
    cv.rectangle(box, (60, 60), (140, 140), 255, -1)
    sobel_8u = cv.Sobel(box, cv.CV_8U, 1, 0, ksize=5)
    # convertScaleAbs saturates at 255; np.uint8(np.absolute(...)) would wrap around instead
    sobel_64f = cv.convertScaleAbs(cv.Sobel(box, cv.CV_64F, 1, 0, ksize=5))
    cvutil.save("task3_depth_cv8u_vs_cv64f.png", np.hstack([box, sobel_8u, sobel_64f]))

    if not args.headless:
        cv.waitKey(0)
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()
