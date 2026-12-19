"""Task 1.1: image segmentation with the distance transform and the watershed algorithm.

Two pipelines:
  --method tutorial  (default, cards.png) Python port of
                     https://docs.opencv.org/4.8.0/d2/dbd/tutorial_distance_transform.html
                     sharpen with a Laplacian -> Otsu -> distance transform -> peaks = markers -> watershed
  --method markers   (coins.jpg) the JS/Python watershed tutorial,
                     https://docs.opencv.org/4.8.0/d7/d1c/tutorial_js_watershed.html
                     Otsu -> opening -> sure background (dilate) and sure foreground (distance > 0.7 max)
                     -> unknown region = 0 in the markers -> watershed, boundaries drawn in red

The tutorials colour the segments randomly; here cvutil.colors() is used so both versions match.
"""
import numpy as np
import cv2 as cv

import cvutil


def tutorial(src, show):
    # Change the background from white to black, since that will help later to extract
    # better results during the use of the distance transform
    src = src.copy()
    src[np.all(src == 255, axis=2)] = 0
    show("Black Background Image", src, "task1_1_tutorial_1_black_background.png")

    # Create a kernel that we will use to sharpen our image: an approximation of the second derivative
    kernel = np.array([[1, 1, 1], [1, -8, 1], [1, 1, 1]], dtype=np.float32)
    # do the laplacian filtering as it is; it can produce negative values, so work in float32
    img_laplacian = cv.filter2D(src, cv.CV_32F, kernel)
    sharp = np.float32(src)
    img_result = sharp - img_laplacian
    img_result = np.clip(img_result, 0, 255).astype("uint8")
    img_laplacian = np.clip(img_laplacian, 0, 255).astype("uint8")
    show("New Sharped Image", img_result, "task1_1_tutorial_2_sharpened.png")

    # Create binary image from source image
    bw = cv.cvtColor(img_result, cv.COLOR_BGR2GRAY)
    _, bw = cv.threshold(bw, 40, 255, cv.THRESH_BINARY | cv.THRESH_OTSU)
    show("Binary Image", bw, "task1_1_tutorial_3_binary.png")

    # Perform the distance transform algorithm and normalize it for range = {0.0, 1.0}
    dist = cv.distanceTransform(bw, cv.DIST_L2, 3)
    cv.normalize(dist, dist, 0, 1.0, cv.NORM_MINMAX)
    show("Distance Transform Image", cv.convertScaleAbs(dist, alpha=255), "task1_1_tutorial_4_distance.png")

    # Threshold to obtain the peaks; these will be the markers for the foreground objects
    _, dist = cv.threshold(dist, 0.4, 1.0, cv.THRESH_BINARY)
    kernel1 = np.ones((3, 3), dtype=np.uint8)
    dist = cv.dilate(dist, kernel1)
    show("Peaks", cv.convertScaleAbs(dist, alpha=255), "task1_1_tutorial_5_peaks.png")

    # Create the CV_8U version of the distance image, needed for findContours()
    dist_8u = dist.astype("uint8")
    contours, _ = cv.findContours(dist_8u, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

    # Create the marker image for the watershed algorithm: foreground markers 1..n, background marker n+1...
    markers = np.zeros(dist.shape, dtype=np.int32)
    for i in range(len(contours)):
        cv.drawContours(markers, contours, i, (i + 1), -1)
    # ... the tutorial uses 255 for the background marker, drawn as a small circle in the top left corner
    cv.circle(markers, (5, 5), 3, (255, 255, 255), -1)
    markers_8u = (markers * 10).astype("uint8")
    show("Markers", markers_8u, "task1_1_tutorial_6_markers.png")

    # Perform the watershed algorithm
    cv.watershed(img_result, markers)
    mark = markers.astype("uint8")
    mark = cv.bitwise_not(mark)
    show("Markers_v2", mark, "task1_1_tutorial_7_markers_v2.png")

    # Fill labeled objects with colors
    colors = cvutil.colors(len(contours))
    dst = np.zeros((markers.shape[0], markers.shape[1], 3), dtype=np.uint8)
    for k in range(len(contours)):
        dst[markers == k + 1] = colors[k]
    show("Final Result", dst, "task1_1_tutorial_8_result.png")
    return len(contours)


def markers_method(src, show):
    gray = cv.cvtColor(src, cv.COLOR_BGR2GRAY)
    _, thresh = cv.threshold(gray, 0, 255, cv.THRESH_BINARY_INV + cv.THRESH_OTSU)
    show("Threshold", thresh, "task1_1_markers_1_threshold.png")

    # noise removal
    kernel = np.ones((3, 3), np.uint8)
    opening = cv.morphologyEx(thresh, cv.MORPH_OPEN, kernel, iterations=2)
    # sure background area
    sure_bg = cv.dilate(opening, kernel, iterations=3)
    show("Sure background", sure_bg, "task1_1_markers_2_sure_bg.png")

    # Finding sure foreground area
    dist = cv.distanceTransform(opening, cv.DIST_L2, 5)
    show("Distance Transform", cv.normalize(dist, None, 0, 255, cv.NORM_MINMAX, cv.CV_8U),
         "task1_1_markers_3_distance.png")
    _, sure_fg = cv.threshold(dist, 0.7 * dist.max(), 255, cv.THRESH_BINARY)
    sure_fg = np.uint8(sure_fg)
    show("Sure foreground", sure_fg, "task1_1_markers_4_sure_fg.png")

    # Finding unknown region
    unknown = cv.subtract(sure_bg, sure_fg)
    show("Unknown", unknown, "task1_1_markers_5_unknown.png")

    # Marker labelling; add one to all labels so that the sure background is not 0, but 1
    n, markers = cv.connectedComponents(sure_fg)
    markers = markers + 1
    # Now, mark the region of unknown with zero
    markers[unknown == 255] = 0
    colors = cvutil.colors(n)
    vis = np.zeros(src.shape, np.uint8)
    for k in range(2, n + 1):
        vis[markers == k] = colors[k - 2]
    vis[markers == 1] = (128, 128, 128)
    show("Markers", vis, "task1_1_markers_6_markers.png")

    markers = cv.watershed(src, markers)
    segments = np.zeros(src.shape, np.uint8)
    for k in range(2, n + 1):
        segments[markers == k] = colors[k - 2]
    show("Segments", segments, "task1_1_markers_7_segments.png")
    result = src.copy()
    result[markers == -1] = (0, 0, 255)
    show("Watershed", result, "task1_1_markers_8_result.png")
    return n - 1


def main():
    p = cvutil.parser(__doc__, None)
    p.add_argument("image", nargs="?", default=None,
                   help="input image (default: ../data/cards.png, or ../data/coins.jpg with --method markers)")
    p.add_argument("--method", choices=["tutorial", "markers"], default="tutorial")
    args = p.parse_args()
    image = args.image or ("cards.png" if args.method == "tutorial" else "coins.jpg")
    src = cvutil.load(image)

    def show(window, img, filename):
        cvutil.show(window, img, filename, args.headless)

    show("Source Image", src, f"task1_1_{args.method}_0_source.png")
    n = tutorial(src, show) if args.method == "tutorial" else markers_method(src, show)
    print(f"{cvutil.stem(image)}: {n} objects (watershed, method {args.method})")
    if not args.headless:
        cv.waitKey()
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()
