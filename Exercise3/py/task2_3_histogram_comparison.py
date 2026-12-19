"""Task 2.3: histogram comparison with cv.compareHist.

Python port of https://docs.opencv.org/4.8.0/d8/dc8/tutorial_histogram_comparison.html :
2D Hue-Saturation histograms (50 x 60 bins) of a base image, its lower half and two test images,
compared with the four methods Correlation, Chi-Square, Intersection and Bhattacharyya.

    python task2_3_histogram_comparison.py                         # the three tutorial images
    python task2_3_histogram_comparison.py base.jpg --test1 a.jpg --test2 b.jpg
"""
import numpy as np
import cv2 as cv

import cvutil

METHOD_NAMES = ["Correlation", "Chi-Square", "Intersection", "Bhattacharyya"]


def hs_histogram(hsv):
    h_bins, s_bins = 50, 60
    hist_size = [h_bins, s_bins]
    # hue varies from 0 to 179, saturation from 0 to 255
    h_ranges, s_ranges = [0, 180], [0, 256]
    ranges = h_ranges + s_ranges  # concat lists
    # Use the 0-th and 1-st channels
    channels = [0, 1]
    hist = cv.calcHist([hsv], channels, None, hist_size, ranges, accumulate=False)
    cv.normalize(hist, hist, alpha=0, beta=1, norm_type=cv.NORM_MINMAX)
    return hist


def histogram_image(hist, scale=4):
    """The H-S histogram as an image: rows = hue, columns = saturation, brightness = bin value."""
    img = cv.convertScaleAbs(hist, alpha=255)
    img = cv.resize(img, None, fx=scale, fy=scale, interpolation=cv.INTER_NEAREST)
    return cv.applyColorMap(img, cv.COLORMAP_JET)


def labeled(img, text, height=200):
    out = cv.resize(img, (int(round(img.shape[1] * height / img.shape[0])), height), interpolation=cv.INTER_AREA)
    out = cv.copyMakeBorder(out, 0, 26, 0, 6, cv.BORDER_CONSTANT, value=(255, 255, 255))
    cv.putText(out, text, (4, height + 18), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv.LINE_AA)
    return out


def main():
    p = cvutil.parser(__doc__, "Histogram_Comparison_Source_0.jpg")
    p.add_argument("--test1", default="Histogram_Comparison_Source_1.jpg")
    p.add_argument("--test2", default="Histogram_Comparison_Source_2.jpg")
    args = p.parse_args()

    src_base = cvutil.load(args.image)
    src_test1 = cvutil.load(args.test1)
    src_test2 = cvutil.load(args.test2)

    # Convert to HSV format; the half image is the lower half of the base image
    hsv_base = cv.cvtColor(src_base, cv.COLOR_BGR2HSV)
    hsv_test1 = cv.cvtColor(src_test1, cv.COLOR_BGR2HSV)
    hsv_test2 = cv.cvtColor(src_test2, cv.COLOR_BGR2HSV)
    hsv_half_down = hsv_base[hsv_base.shape[0] // 2:, :]

    hist_base = hs_histogram(hsv_base)
    hist_half_down = hs_histogram(hsv_half_down)
    hist_test1 = hs_histogram(hsv_test1)
    hist_test2 = hs_histogram(hsv_test2)

    print(f"{'method':<14} {'Perfect':>10} {'Base-Half':>10} {'Base-Test1':>10} {'Base-Test2':>10}")
    rows = []
    for compare_method in range(4):
        base_base = cv.compareHist(hist_base, hist_base, compare_method)
        base_half = cv.compareHist(hist_base, hist_half_down, compare_method)
        base_test1 = cv.compareHist(hist_base, hist_test1, compare_method)
        base_test2 = cv.compareHist(hist_base, hist_test2, compare_method)
        rows.append((METHOD_NAMES[compare_method], base_base, base_half, base_test1, base_test2))
        print(f"{METHOD_NAMES[compare_method]:<14} {base_base:>10.4f} {base_half:>10.4f} {base_test1:>10.4f} {base_test2:>10.4f}")
    print("(Correlation, Intersection: higher = more similar; Chi-Square, Bhattacharyya: lower = more similar)")

    with open(cvutil.save_path("task2_3_comparison.csv"), "w") as f:
        f.write("method,perfect,base_half,base_test1,base_test2\n")
        for r in rows:
            f.write(r[0] + "," + ",".join(f"{v:.6f}" for v in r[1:]) + "\n")
    print("saved output/task2_3_comparison.csv")

    half_bgr = src_base[src_base.shape[0] // 2:, :]
    images = np.hstack([labeled(src_base, "base"), labeled(half_bgr, "half (lower)"),
                        labeled(src_test1, "test 1"), labeled(src_test2, "test 2")])
    hists = np.hstack([labeled(histogram_image(h), t, 200) for h, t in
                       [(hist_base, "H-S base"), (hist_half_down, "H-S half"),
                        (hist_test1, "H-S test 1"), (hist_test2, "H-S test 2")]])
    cvutil.show("Images", images, "task2_3_images.png", args.headless)
    cvutil.show("H-S histograms (rows: hue 0..180, columns: saturation 0..256)", hists,
                "task2_3_hs_histograms.png", args.headless)
    if not args.headless:
        cv.waitKey(0)
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()
