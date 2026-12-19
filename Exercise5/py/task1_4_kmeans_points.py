"""Task 1.4a: k-means clustering of random 2-D points.

Python port of the C++ sample https://docs.opencv.org/4.8.0/d9/dde/samples_2cpp_2kmeans_8cpp-example.html
Each round draws 2-5 Gaussian clusters with up to 1000 points in total, shuffles them and clusters them with
cv.kmeans (k-means++ init, 3 attempts). Points are coloured by cluster; the circles are the cluster centers.

The sample uses its own cv::RNG(12345); here every random number comes from the global RNG (cv.randu, cv.randn,
cv.randShuffle, kmeans itself) seeded with cv.setRNGSeed(12345), so Python and C++ draw exactly the same data.
Interactive: any key = next round, ESC or q = quit. Headless: --rounds rounds (default 3).
"""
import numpy as np
import cv2 as cv

import cvutil

MAX_CLUSTERS = 5
colorTab = [(0, 0, 255), (0, 255, 0), (255, 100, 100), (255, 0, 255), (0, 255, 255)]


def uniform(a, b):
    """Random integer in [a, b) from the global RNG."""
    v = np.zeros((1, 1), np.int32)
    cv.randu(v, a, b)
    return int(v[0, 0])


def main():
    p = cvutil.parser(__doc__, None)
    p.add_argument("--rounds", type=int, default=3, help="number of rounds in headless mode (default 3)")
    args = p.parse_args()

    img = np.zeros((500, 500, 3), np.uint8)
    cv.setRNGSeed(12345)

    rnd = 0
    while True:
        rnd += 1
        clusterCount = uniform(2, MAX_CLUSTERS + 1)
        sampleCount = uniform(1, 1001)
        points = np.zeros((sampleCount, 1, 2), np.float32)
        clusterCount = min(clusterCount, sampleCount)

        # generate random sample from multigaussian distribution
        true_centers = []
        for k in range(clusterCount):
            center = (uniform(0, img.shape[1]), uniform(0, img.shape[0]))
            true_centers.append(center)
            end = sampleCount if k == clusterCount - 1 else (k + 1) * sampleCount // clusterCount
            pointChunk = points[k * sampleCount // clusterCount:end]
            cv.randn(pointChunk, center, (img.shape[1] * 0.05, img.shape[0] * 0.05))

        cv.randShuffle(points, 1)

        compactness, labels, centers = cv.kmeans(
            points, clusterCount, None, (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_COUNT, 10, 1.0), 3,
            cv.KMEANS_PP_CENTERS)

        img[:] = 0
        for i in range(sampleCount):
            clusterIdx = int(labels[i, 0])
            ipt = (int(round(points[i, 0, 0])), int(round(points[i, 0, 1])))
            cv.circle(img, ipt, 2, colorTab[clusterIdx], cv.FILLED, cv.LINE_AA)
        for i, c in enumerate(centers):
            cv.circle(img, (int(round(c[0])), int(round(c[1]))), 40, colorTab[i], 1, cv.LINE_AA)

        print(f"round {rnd}: {sampleCount} points, {clusterCount} clusters, compactness {compactness:.1f}")
        print("  true centers:  " + "  ".join(f"({x}, {y})" for x, y in sorted(true_centers)))
        print("  k-means:       " + "  ".join(f"({x:.0f}, {y:.0f})" for x, y in sorted(map(tuple, centers))))
        cvutil.show("clusters", img, f"task1_4_kmeans_points_{rnd}.png", args.headless)

        if args.headless:
            if rnd >= args.rounds:
                break
        else:
            key = cv.waitKey(0) & 0xFF
            if key in (27, ord("q"), ord("Q")):  # 'ESC'
                break
    cv.destroyAllWindows()


if __name__ == "__main__":
    main()
