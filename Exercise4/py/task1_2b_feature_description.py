"""Task 1.2b: feature description and brute-force matching.

Python port of https://docs.opencv.org/4.8.0/d5/dde/tutorial_feature_description.html
detectAndCompute on both images, BFMatcher.match (best match for every descriptor, no filtering),
drawMatches. SIFT (NORM_L2) replaces the non-free SURF; ORB/AKAZE use NORM_HAMMING.
"""
import cv2 as cv

import cvutil
import features


def main():
    p = cvutil.parser(__doc__, "box.png")
    p.add_argument("scene", nargs="?", default="box_in_scene.png", help="second image (default box_in_scene.png)")
    p.add_argument("--detector", choices=features.NAMES, default="sift", help="sift, orb or akaze (default sift)")
    args = p.parse_args()

    img1 = cvutil.load(args.image, cv.IMREAD_GRAYSCALE)
    img2 = cvutil.load(args.scene, cv.IMREAD_GRAYSCALE)
    detector, norm = features.create(args.detector)
    keypoints1, descriptors1 = detector.detectAndCompute(img1, None)
    keypoints2, descriptors2 = detector.detectAndCompute(img2, None)

    matcher = cv.BFMatcher(norm)
    matches = matcher.match(descriptors1, descriptors2)
    print(f"{args.detector}: {len(keypoints1)} + {len(keypoints2)} keypoints, {len(matches)} matches "
          f"(descriptor size {descriptors1.shape[1]}, {descriptors1.dtype})")

    img_matches = cv.drawMatches(img1, keypoints1, img2, keypoints2, matches, None)
    cvutil.show("Matches", img_matches, f"task1_2b_bf_matches_{args.detector}.png", args.headless)
    if not args.headless:
        cv.waitKey()
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()
