"""Task 1.4b: colour quantization with k-means.

Python tutorial https://docs.opencv.org/4.8.0/d1/d5c/tutorial_py_kmeans_opencv.html (third example):
every pixel is a 3-D sample (B, G, R); cv.kmeans groups them into K clusters and each pixel is replaced by
its cluster center, so the image keeps only K colours. Run for each K in --k (default 2,4,8; the tutorial uses 8).
"""
import numpy as np
import cv2 as cv

import cvutil


def main():
    p = cvutil.parser(__doc__, "home.jpg")
    p.add_argument("--k", default="2,4,8", help="comma separated numbers of colours (default 2,4,8)")
    args = p.parse_args()

    img = cvutil.load(args.image)
    name = cvutil.stem(args.image)
    Z = img.reshape((-1, 3))

    # convert to np.float32
    Z = np.float32(Z)

    # define criteria, number of clusters(K) and apply kmeans()
    criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    cv.setRNGSeed(12345)  # KMEANS_RANDOM_CENTERS draws from the global RNG; fixed seed = repeatable result

    cvutil.show("original", img, f"task1_4_{name}_original.png", args.headless)
    for K in (int(k) for k in args.k.split(",")):
        ret, label, center = cv.kmeans(Z, K, None, criteria, 10, cv.KMEANS_RANDOM_CENTERS)

        # Now convert back into uint8, and make original image
        center = np.uint8(center)
        res = center[label.flatten()]
        res2 = res.reshape((img.shape))

        # mean distance of a pixel to its colour (the compactness is the sum of squared distances)
        rmse = np.sqrt(ret / Z.shape[0])
        print(f"K = {K:>2}: compactness {ret:.4g}, RMS colour error {rmse:.1f}, colours (BGR): "
              + " ".join(f"({b},{g},{r})" for b, g, r in center))
        cvutil.show(f"K = {K}", res2, f"task1_4_{name}_k{K}.png", args.headless)

    if not args.headless:
        cv.waitKey(0)
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()
