"""Task 1.1b: Shi-Tomasi corner detector (goodFeaturesToTrack).

Python port of https://docs.opencv.org/4.8.0/d8/dd8/tutorial_good_features_to_track.html
qualityLevel 0.01, minDistance 10, blockSize 3, gradientSize 3, no Harris; the trackbar sets maxCorners.
"""
import random

import cv2 as cv

import cvutil

SOURCE_WINDOW = "Image"
MAX_CORNERS = 100


def good_features(src, src_gray, max_corners, rng):
    max_corners = max(max_corners, 1)
    corners = cv.goodFeaturesToTrack(src_gray, max_corners, 0.01, 10, None,
                                     blockSize=3, gradientSize=3, useHarrisDetector=False, k=0.04)
    corners = [] if corners is None else corners
    copy = src.copy()
    for c in corners:
        cv.circle(copy, (int(c[0, 0]), int(c[0, 1])), 4,
                  (rng.randint(0, 256), rng.randint(0, 256), rng.randint(0, 256)), cv.FILLED)
    return copy, corners


def main():
    p = cvutil.parser(__doc__, "pic3.png")
    p.add_argument("--max-corners", type=int, default=23, help="maximum number of corners (default 23)")
    args = p.parse_args()

    src = cvutil.load(args.image)
    src_gray = cv.cvtColor(src, cv.COLOR_BGR2GRAY)
    rng = random.Random(12345)
    copy, corners = good_features(src, src_gray, args.max_corners, rng)
    print(f"{cvutil.stem(args.image)}: number of corners detected: {len(corners)}")
    for c in corners[:5]:
        print(f"  ({c[0, 0]:.0f}, {c[0, 1]:.0f})")
    cvutil.show(SOURCE_WINDOW, copy, f"task1_1b_shi_tomasi_{args.max_corners}.png", args.headless)
    if args.headless:
        return

    def good_features_to_track_demo(val):
        copy, corners = good_features(src, src_gray, val, rng)
        print("** Number of corners detected:", len(corners))
        cv.imshow(SOURCE_WINDOW, copy)

    cv.createTrackbar("Max corners:", SOURCE_WINDOW, args.max_corners, MAX_CORNERS, good_features_to_track_demo)
    cv.waitKey()
    cv.destroyAllWindows()


if __name__ == "__main__":
    main()
