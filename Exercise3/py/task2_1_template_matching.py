"""Task 2.1: template matching with all six cv.matchTemplate methods, optionally with a mask.

Python port of https://docs.opencv.org/4.8.0/de/da9/tutorial_template_matching.html .
As in the tutorial, the mask is used only by the methods that accept it here: TM_SQDIFF and TM_CCORR_NORMED.

Interactive: "Source Image" with the method trackbar and the "Result window" (the normalized match map).
Headless: every method is run; for each one the source with the best match and the match map are saved
side by side, and the best location and raw score are printed.

Examples:
    python task2_1_template_matching.py                                          # tutorial images
    python task2_1_template_matching.py lena_tmpl.jpg --templ tmpl.png --mask mask.png
"""
import numpy as np
import cv2 as cv

import cvutil

METHODS = [("TM_SQDIFF", cv.TM_SQDIFF), ("TM_SQDIFF_NORMED", cv.TM_SQDIFF_NORMED),
           ("TM_CCORR", cv.TM_CCORR), ("TM_CCORR_NORMED", cv.TM_CCORR_NORMED),
           ("TM_CCOEFF", cv.TM_CCOEFF), ("TM_CCOEFF_NORMED", cv.TM_CCOEFF_NORMED)]
IMAGE_WINDOW = "Source Image"
RESULT_WINDOW = "Result window"
TRACKBAR_LABEL = "Method: \n 0: SQDIFF \n 1: SQDIFF NORMED \n 2: TM CCORR \n 3: TM CCORR NORMED \n 4: TM COEFF \n 5: TM COEFF NORMED"


def matching_method(img, templ, mask, match_method):
    img_display = img.copy()
    method_accepts_mask = (cv.TM_SQDIFF == match_method or match_method == cv.TM_CCORR_NORMED)
    if mask is not None and method_accepts_mask:
        result = cv.matchTemplate(img, templ, match_method, None, mask)
    else:
        result = cv.matchTemplate(img, templ, match_method)

    # the raw best value, before the map is normalized to 0..1 for display as in the tutorial
    min_val, max_val, min_loc, max_loc = cv.minMaxLoc(result)
    cv.normalize(result, result, 0, 1, cv.NORM_MINMAX, -1)

    # For SQDIFF and SQDIFF_NORMED, the best matches are lower values. For all the other methods, the higher the better
    if match_method in (cv.TM_SQDIFF, cv.TM_SQDIFF_NORMED):
        match_loc, value = min_loc, min_val
    else:
        match_loc, value = max_loc, max_val

    h, w = templ.shape[:2]
    cv.rectangle(img_display, match_loc, (match_loc[0] + w, match_loc[1] + h), (0, 0, 0), 2, 8, 0)
    cv.rectangle(result, match_loc, (match_loc[0] + w, match_loc[1] + h), (0, 0, 0), 2, 8, 0)
    return img_display, result, match_loc, value


def side_by_side(img_display, result):
    res8 = cv.cvtColor(cv.convertScaleAbs(result, alpha=255), cv.COLOR_GRAY2BGR)
    h = max(img_display.shape[0], res8.shape[0])
    pad = lambda im: cv.copyMakeBorder(im, 0, h - im.shape[0], 0, 0, cv.BORDER_CONSTANT, value=(255, 255, 255))
    gap = np.full((h, 10, 3), 255, np.uint8)
    return np.hstack([pad(img_display), gap, pad(res8)])


def main():
    p = cvutil.parser(__doc__, "Template_Matching_Original_Image.jpg")
    p.add_argument("--templ", default="Template_Matching_Template_Image.jpg", help="template image")
    p.add_argument("--mask", default=None, help="optional mask, same size as the template")
    args = p.parse_args()

    img = cvutil.load(args.image)
    templ = cvutil.load(args.templ)
    mask = cvutil.load(args.mask) if args.mask else None
    name = cvutil.stem(args.image) + ("_mask" if mask is not None else "")

    print(f"{cvutil.stem(args.image)} ({img.shape[1]}x{img.shape[0]}), template {cvutil.stem(args.templ)} "
          f"({templ.shape[1]}x{templ.shape[0]})" + (f", mask {cvutil.stem(args.mask)}" if mask is not None else ""))
    for i, (mname, method) in enumerate(METHODS):
        img_display, result, loc, value = matching_method(img, templ, mask, method)
        used_mask = mask is not None and method in (cv.TM_SQDIFF, cv.TM_CCORR_NORMED)
        print(f"  {i} {mname:<17} best at ({loc[0]:3d}, {loc[1]:3d})  value {value:.6g}" + ("  (masked)" if used_mask else ""))
        cvutil.save(f"task2_1_{name}_{i}_{mname}.png", side_by_side(img_display, result))

    if args.headless:
        return

    def on_trackbar(val):
        img_display, result, _, _ = matching_method(img, templ, mask, METHODS[val][1])
        cv.imshow(IMAGE_WINDOW, img_display)
        cv.imshow(RESULT_WINDOW, result)

    cv.namedWindow(IMAGE_WINDOW, cv.WINDOW_AUTOSIZE)
    cv.namedWindow(RESULT_WINDOW, cv.WINDOW_AUTOSIZE)
    cv.createTrackbar(TRACKBAR_LABEL, IMAGE_WINDOW, 0, len(METHODS) - 1, on_trackbar)
    on_trackbar(0)
    cv.waitKey(0)
    cv.destroyAllWindows()


if __name__ == "__main__":
    main()
