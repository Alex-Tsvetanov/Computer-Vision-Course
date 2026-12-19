"""Task 1.2c: feature matching with FLANN and Lowe's ratio test.

Python port of https://docs.opencv.org/4.8.0/d5/d6f/tutorial_feature_flann_matcher.html
(the matching step between the description and homography tutorials). knnMatch with k = 2 and
keep a match only if it is clearly better than the second best: d1 < ratio * d2 (ratio 0.7).
SIFT replaces SURF; for the binary ORB/AKAZE descriptors FLANN uses an LSH index.
"""
import cv2 as cv

import cvutil
import features


def flann_matcher(norm):
    if norm == cv.NORM_L2:
        return cv.DescriptorMatcher_create(cv.DescriptorMatcher_FLANNBASED)
    # FLANN_INDEX_LSH = 6 for binary descriptors
    return cv.FlannBasedMatcher(dict(algorithm=6, table_number=6, key_size=12, multi_probe_level=1), {})


def ratio_test(knn_matches, ratio):
    return [m[0] for m in knn_matches if len(m) == 2 and m[0].distance < ratio * m[1].distance]


def main():
    p = cvutil.parser(__doc__, "box.png")
    p.add_argument("scene", nargs="?", default="box_in_scene.png", help="second image (default box_in_scene.png)")
    p.add_argument("--detector", choices=features.NAMES, default="sift", help="sift, orb or akaze (default sift)")
    p.add_argument("--ratio", type=float, default=0.7, help="ratio test threshold (default 0.7)")
    args = p.parse_args()

    img1 = cvutil.load(args.image, cv.IMREAD_GRAYSCALE)
    img2 = cvutil.load(args.scene, cv.IMREAD_GRAYSCALE)
    detector, norm = features.create(args.detector)
    keypoints1, descriptors1 = detector.detectAndCompute(img1, None)
    keypoints2, descriptors2 = detector.detectAndCompute(img2, None)

    knn_matches = flann_matcher(norm).knnMatch(descriptors1, descriptors2, 2)
    good_matches = ratio_test(knn_matches, args.ratio)
    print(f"{args.detector}: {len(knn_matches)} knn matches, {len(good_matches)} pass the ratio test {args.ratio}")

    img_matches = cv.drawMatches(img1, keypoints1, img2, keypoints2, good_matches, None,
                                 matchColor=(0, 255, 0), singlePointColor=(255, 0, 0),
                                 flags=cv.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    cvutil.show("Good Matches", img_matches, f"task1_2c_flann_matches_{args.detector}.png", args.headless)
    if not args.headless:
        cv.waitKey()
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()
