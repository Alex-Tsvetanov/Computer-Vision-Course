"""Task 1.2a: feature detection.

Python port of https://docs.opencv.org/4.8.0/d7/d66/tutorial_feature_detection.html
The tutorial uses SURF (minHessian 400), which is patented and only in the non-free contrib build,
so SIFT, ORB and AKAZE are used instead. Keypoints are drawn with drawKeypoints.
"""
import cv2 as cv

import cvutil
import features


def main():
    p = cvutil.parser(__doc__, "box.png")
    p.add_argument("--detector", choices=features.NAMES + ["all"], default="all",
                   help="sift, orb, akaze or all (default all)")
    args = p.parse_args()

    src = cvutil.load(args.image, cv.IMREAD_GRAYSCALE)
    names = features.NAMES if args.detector == "all" else [args.detector]
    for name in names:
        detector, _ = features.create(name)
        keypoints = detector.detect(src)
        print(f"{name}: {len(keypoints)} keypoints")
        img_keypoints = cv.drawKeypoints(src, keypoints, None)
        cvutil.show(f"Keypoints ({name})", img_keypoints, f"task1_2a_keypoints_{name}.png", args.headless)
        rich = cv.drawKeypoints(src, keypoints, None, flags=cv.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
        cvutil.save(f"task1_2a_keypoints_{name}_rich.png", rich)
    if not args.headless:
        cv.waitKey()
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()
