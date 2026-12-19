"""Task 1.4: connected components labelling and filtering the components by their statistics.

Part 1 is a Python port of the OpenCV sample samples/cpp/connected_components.cpp
(https://docs.opencv.org/4.8.0/de/d01/samples_2cpp_2connected_components_8cpp-example.html):
threshold with a trackbar (below 128: objects darker than the threshold, otherwise brighter),
cv.connectedComponents with 8-connectivity, every label in its own colour.

Part 2 follows https://pyimagesearch.com/2021/02/22/opencv-connected-component-labeling-and-analysis/ :
cv.connectedComponentsWithStats gives for every component its bounding box, area and centroid;
components outside --min/max-area, --min/max-w, --min/max-h are dropped, the kept ones form a mask.

Examples:
    python task1_4_connected_components.py                          # stuff.jpg, objects darker than 100, area 500..10000
    python task1_4_connected_components.py blobs.png --min-w 60 --max-h 30     # flat, wide shapes
"""
import numpy as np
import cv2 as cv

import cvutil


def binarize(img, threshval):
    return np.uint8(img < threshval) * 255 if threshval < 128 else np.uint8(img > threshval) * 255


def label_image(bw):
    n_labels, labels = cv.connectedComponents(bw, connectivity=8)
    colors = [(0, 0, 0)] + cvutil.colors(n_labels - 1)
    dst = np.array(colors, np.uint8)[labels]
    return n_labels, dst


def main():
    p = cvutil.parser(__doc__, "stuff.jpg")
    p.add_argument("--thresh", type=int, default=100, help="threshold (default 100, as in the sample)")
    p.add_argument("--min-area", type=int, default=500)
    p.add_argument("--max-area", type=int, default=10000)
    p.add_argument("--min-w", type=int, default=0)
    p.add_argument("--max-w", type=int, default=100000)
    p.add_argument("--min-h", type=int, default=0)
    p.add_argument("--max-h", type=int, default=100000)
    args = p.parse_args()

    src = cvutil.load(args.image)
    img = cv.cvtColor(src, cv.COLOR_BGR2GRAY)
    name = cvutil.stem(args.image)

    # Part 1: the sample
    bw = binarize(img, args.thresh)
    n_labels, dst = label_image(bw)
    cvutil.save(f"task1_4_{name}_binary.png", bw)
    cvutil.save(f"task1_4_{name}_components.png", dst)

    # Part 2: statistics of every component and filtering
    n, labels, stats, centroids = cv.connectedComponentsWithStats(bw, connectivity=8)
    mask = np.zeros(img.shape, np.uint8)
    annotated = src.copy()
    kept = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        keep = (args.min_area <= area <= args.max_area and args.min_w <= w <= args.max_w
                and args.min_h <= h <= args.max_h)
        if keep:
            kept.append(i)
            mask[labels == i] = 255
            cv.rectangle(annotated, (x, y), (x + w - 1, y + h - 1), (0, 255, 0), 2)
            cv.circle(annotated, (int(round(centroids[i][0])), int(round(centroids[i][1]))), 2, (0, 0, 255), -1)
    print(f"{name}: threshold {args.thresh}, {n_labels - 1} components (background excluded), "
          f"{len(kept)} kept by area {args.min_area}..{args.max_area}, w {args.min_w}..{args.max_w}, "
          f"h {args.min_h}..{args.max_h}")
    if len(kept) <= 20:
        print(f"{'label':>5} {'x':>4} {'y':>4} {'w':>4} {'h':>4} {'area':>6} {'cx':>7} {'cy':>7}")
        for i in kept:
            x, y, w, h, area = stats[i]
            print(f"{i:>5} {x:>4} {y:>4} {w:>4} {h:>4} {area:>6} {centroids[i][0]:>7.1f} {centroids[i][1]:>7.1f}")
    cvutil.put_label(annotated, f"{len(kept)} of {n - 1} components", (10, annotated.shape[0] - 10), 0.6)
    cvutil.save(f"task1_4_{name}_filtered_mask.png", mask)
    cvutil.save(f"task1_4_{name}_filtered.png", annotated)

    if args.headless:
        return

    threshval = args.thresh

    def on_trackbar(val):
        bw = binarize(img, val)
        _, dst = label_image(bw)
        cv.imshow("Connected Components", dst)

    cv.imshow("Image", img)
    cv.imshow("Filtered components", annotated)
    cv.imshow("Filtered mask", mask)
    cv.namedWindow("Connected Components", cv.WINDOW_AUTOSIZE)
    cv.createTrackbar("Threshold", "Connected Components", threshval, 255, on_trackbar)
    on_trackbar(threshval)
    cv.waitKey(0)
    cv.destroyAllWindows()


if __name__ == "__main__":
    main()
