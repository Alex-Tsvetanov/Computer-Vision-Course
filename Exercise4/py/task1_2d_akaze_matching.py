"""Task 1.2d: AKAZE local features matching.

Python port of https://docs.opencv.org/4.8.0/db/d70/tutorial_akaze_matching.html
graf1 / graf3 from the Oxford affine set (https://www.robots.ox.ac.uk/~vgg/data/affine) and the
ground-truth homography H1to3p.xml. AKAZE keypoints, brute-force Hamming knnMatch, ratio test 0.8;
a match is an inlier if the homography maps the first keypoint within 2.5 px of the second.
"""
import numpy as np
import cv2 as cv

import cvutil

INLIER_THRESHOLD = 2.5  # distance threshold to identify inliers with the homography check
NN_MATCH_RATIO = 0.8    # nearest neighbour matching ratio


def main():
    p = cvutil.parser(__doc__, "graf1.png")
    p.add_argument("image2", nargs="?", default="graf3.png", help="second image (default graf3.png)")
    p.add_argument("homography", nargs="?", default="H1to3p.xml", help="ground truth (default H1to3p.xml)")
    args = p.parse_args()

    img1 = cvutil.load(args.image, cv.IMREAD_GRAYSCALE)
    img2 = cvutil.load(args.image2, cv.IMREAD_GRAYSCALE)
    fs = cv.FileStorage(cvutil.data_path(args.homography), cv.FILE_STORAGE_READ)
    homography = fs.getFirstTopLevelNode().mat()

    akaze = cv.AKAZE_create()
    kpts1, desc1 = akaze.detectAndCompute(img1, None)
    kpts2, desc2 = akaze.detectAndCompute(img2, None)

    matcher = cv.DescriptorMatcher_create(cv.DescriptorMatcher_BRUTEFORCE_HAMMING)
    nn_matches = matcher.knnMatch(desc1, desc2, 2)

    matched1, matched2 = [], []
    for m, n in nn_matches:
        if m.distance < NN_MATCH_RATIO * n.distance:
            matched1.append(kpts1[m.queryIdx])
            matched2.append(kpts2[m.trainIdx])

    inliers1, inliers2, good_matches = [], [], []
    for i, m in enumerate(matched1):
        col = np.ones((3, 1), dtype=np.float64)
        col[0:2, 0] = m.pt
        col = np.dot(homography, col)
        col /= col[2, 0]
        dist = np.sqrt(pow(col[0, 0] - matched2[i].pt[0], 2) + pow(col[1, 0] - matched2[i].pt[1], 2))
        if dist < INLIER_THRESHOLD:
            good_matches.append(cv.DMatch(len(inliers1), len(inliers2), 0))
            inliers1.append(matched1[i])
            inliers2.append(matched2[i])

    res = cv.drawMatches(img1, inliers1, img2, inliers2, good_matches, None)
    cvutil.show("result", res, "task1_2d_akaze_result.png", args.headless)

    inlier_ratio = len(inliers1) / float(len(matched1))
    print("A-KAZE Matching Results")
    print("*******************************")
    print("# Keypoints 1:                        \t", len(kpts1))
    print("# Keypoints 2:                        \t", len(kpts2))
    print("# Matches:                            \t", len(matched1))
    print("# Inliers:                            \t", len(inliers1))
    print(f"# Inliers Ratio:                      \t {inlier_ratio:.4f}")
    if not args.headless:
        cv.waitKey()
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()
