"""Task 7 (independent): build a binary image from an input image by applying,
in sequence, a smoothing filter, a differential operator and a threshold operation.

    input -> grayscale -> filter -> differential operator -> |gradient| (8-bit) -> threshold -> binary

Examples:
    python task7_binary_pipeline.py                                  # Gaussian + Sobel + Otsu on lena.jpg
    python task7_binary_pipeline.py ../data/stuff.jpg --filter median --operator laplace --threshold fixed --value 40
    python task7_binary_pipeline.py --filter bilateral --operator scharr --threshold adaptive
"""
import numpy as np
import cv2 as cv

import cvutil

FILTERS = {
    "box": lambda img, k: cv.blur(img, (k, k)),
    "gaussian": lambda img, k: cv.GaussianBlur(img, (k, k), 0),
    "median": lambda img, k: cv.medianBlur(img, k),
    "bilateral": lambda img, k: cv.bilateralFilter(img, k, k * 2, k / 2),
}


def sobel(img):
    gx = cv.Sobel(img, cv.CV_16S, 1, 0, ksize=3)
    gy = cv.Sobel(img, cv.CV_16S, 0, 1, ksize=3)
    return cv.addWeighted(cv.convertScaleAbs(gx), 0.5, cv.convertScaleAbs(gy), 0.5, 0)


def scharr(img):
    gx = cv.Scharr(img, cv.CV_16S, 1, 0)
    gy = cv.Scharr(img, cv.CV_16S, 0, 1)
    return cv.addWeighted(cv.convertScaleAbs(gx), 0.5, cv.convertScaleAbs(gy), 0.5, 0)


def laplace(img):
    return cv.convertScaleAbs(cv.Laplacian(img, cv.CV_16S, ksize=3))


OPERATORS = {"sobel": sobel, "scharr": scharr, "laplace": laplace}


def threshold(img, method, value):
    if method == "fixed":
        _, dst = cv.threshold(img, value, 255, cv.THRESH_BINARY)
        return dst, value
    if method == "otsu":
        t, dst = cv.threshold(img, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
        return dst, t
    # adaptive: an edge pixel must be noticeably stronger than its neighbourhood
    dst = cv.adaptiveThreshold(img, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY, 15, -value)
    return dst, None


def labelled(img, text):
    out = cv.cvtColor(img, cv.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
    cv.putText(out, text, (8, 24), cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv.LINE_AA)
    cv.putText(out, text, (8, 24), cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 1, cv.LINE_AA)
    return out


def main():
    p = cvutil.parser(__doc__, "lena.jpg")
    p.add_argument("--filter", choices=FILTERS, default="gaussian")
    p.add_argument("--ksize", type=int, default=5, help="odd filter kernel size (default 5)")
    p.add_argument("--operator", choices=OPERATORS, default="sobel")
    p.add_argument("--threshold", choices=["fixed", "otsu", "adaptive"], default="otsu")
    p.add_argument("--value", type=int, default=40,
                   help="threshold for 'fixed', offset for 'adaptive' (default 40)")
    args = p.parse_args()
    if args.ksize % 2 == 0:
        p.error("--ksize must be odd")

    src = cvutil.load(args.image)
    gray = cv.cvtColor(src, cv.COLOR_BGR2GRAY)
    smoothed = FILTERS[args.filter](gray, args.ksize)
    gradient = OPERATORS[args.operator](smoothed)
    binary, t = threshold(gradient, args.threshold, args.value)

    white = np.count_nonzero(binary) / binary.size
    t_text = f", T={t:.0f}" if t is not None else ""
    print(f"{args.filter}(k={args.ksize}) -> {args.operator} -> {args.threshold}{t_text}: "
          f"{white:.1%} of the pixels are edge pixels")

    tag = f"{args.filter}_{args.operator}_{args.threshold}"
    cvutil.save(f"task7_{tag}_binary.png", binary)
    montage = np.vstack([
        np.hstack([labelled(src, "input"), labelled(smoothed, f"{args.filter} k={args.ksize}")]),
        np.hstack([labelled(gradient, args.operator), labelled(binary, f"{args.threshold}{t_text}")]),
    ])
    cvutil.show("Filter -> operator -> threshold", montage, f"task7_{tag}_steps.png", args.headless)
    if not args.headless:
        cv.waitKey(0)
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()
