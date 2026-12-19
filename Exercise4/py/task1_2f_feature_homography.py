"""Task 1.2f: features2D + homography to find a known object.

Python port of https://docs.opencv.org/4.8.0/d7/dff/tutorial_feature_homography.html
SIFT (instead of SURF) + FLANN knnMatch + ratio test 0.75, then findHomography with RANSAC; the object's
corners are mapped into the scene with perspectiveTransform and drawn as a green quadrilateral.
"""
import numpy as np
import cv2 as cv

import cvutil
import features
from task1_2c_flann_matching import flann_matcher, ratio_test


def main():
    p = cvutil.parser(__doc__, "box.png")
    p.add_argument("scene", nargs="?", default="box_in_scene.png", help="scene image (default box_in_scene.png)")
    p.add_argument("--detector", choices=features.NAMES, default="sift", help="sift, orb or akaze (default sift)")
    p.add_argument("--ratio", type=float, default=0.75, help="ratio test threshold (default 0.75)")
    args = p.parse_args()

    img_object = cvutil.load(args.image, cv.IMREAD_GRAYSCALE)
    img_scene = cvutil.load(args.scene, cv.IMREAD_GRAYSCALE)
    detector, norm = features.create(args.detector)
    keypoints_obj, descriptors_obj = detector.detectAndCompute(img_object, None)
    keypoints_scene, descriptors_scene = detector.detectAndCompute(img_scene, None)

    knn_matches = flann_matcher(norm).knnMatch(descriptors_obj, descriptors_scene, 2)
    good_matches = ratio_test(knn_matches, args.ratio)

    img_matches = cv.drawMatches(img_object, keypoints_obj, img_scene, keypoints_scene, good_matches, None,
                                 flags=cv.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    if len(good_matches) < 4:
        raise SystemExit(f"only {len(good_matches)} good matches, need at least 4 for a homography")

    obj = np.float32([keypoints_obj[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    scene = np.float32([keypoints_scene[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    H, mask = cv.findHomography(obj, scene, cv.RANSAC)

    h, w = img_object.shape
    obj_corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    scene_corners = cv.perspectiveTransform(obj_corners, H)
    # the scene is drawn to the right of the object in img_matches
    shifted = scene_corners + np.float32([w, 0])
    for i in range(4):
        a, b = shifted[i, 0], shifted[(i + 1) % 4, 0]
        cv.line(img_matches, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), (0, 255, 0), 4)

    print(f"{args.detector}: {len(good_matches)} good matches, {int(mask.sum())} RANSAC inliers")
    print("object corners in the scene:", " ".join(f"({c[0, 0]:.0f}, {c[0, 1]:.0f})" for c in scene_corners))
    cvutil.show("Good Matches & Object detection", img_matches, f"task1_2f_homography_{args.detector}.png",
                args.headless)
    if not args.headless:
        cv.waitKey()
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()
