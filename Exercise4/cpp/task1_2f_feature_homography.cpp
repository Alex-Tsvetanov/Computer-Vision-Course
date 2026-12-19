// Task 1.2f: features2D + homography to find a known object.
//
// https://docs.opencv.org/4.8.0/d7/dff/tutorial_feature_homography.html
// SIFT (instead of SURF) + FLANN knnMatch + ratio test 0.75, then findHomography with RANSAC; the object's
// corners are mapped into the scene with perspectiveTransform and drawn as a green quadrilateral.
//
// Usage (same as task1_2f_feature_homography.py): [object] [scene] [--detector sift|orb|akaze] [--ratio R]
#include <cstdio>

#include <opencv2/calib3d.hpp>

#include "common.hpp"
#include "features.hpp"

int main(int argc, char** argv) {
    ex4::Args args(argc, argv, "box.png");
    const auto& pos = args.positional;
    std::string name = args.get("detector", "sift");
    const float ratio = static_cast<float>(args.getDouble("ratio", 0.75));
    cv::Mat img_object = ex4::load(pos.size() > 0 ? pos[0] : "box.png", cv::IMREAD_GRAYSCALE);
    cv::Mat img_scene = ex4::load(pos.size() > 1 ? pos[1] : "box_in_scene.png", cv::IMREAD_GRAYSCALE);

    int norm;
    cv::Ptr<cv::Feature2D> detector = ex4::createDetector(name, norm);
    std::vector<cv::KeyPoint> keypoints_object, keypoints_scene;
    cv::Mat descriptors_object, descriptors_scene;
    detector->detectAndCompute(img_object, cv::noArray(), keypoints_object, descriptors_object);
    detector->detectAndCompute(img_scene, cv::noArray(), keypoints_scene, descriptors_scene);

    std::vector<std::vector<cv::DMatch>> knn_matches;
    ex4::flannMatcher(norm)->knnMatch(descriptors_object, descriptors_scene, knn_matches, 2);
    std::vector<cv::DMatch> good_matches = ex4::ratioTest(knn_matches, ratio);

    cv::Mat img_matches;
    cv::drawMatches(img_object, keypoints_object, img_scene, keypoints_scene, good_matches, img_matches,
                    cv::Scalar::all(-1), cv::Scalar::all(-1), std::vector<char>(),
                    cv::DrawMatchesFlags::NOT_DRAW_SINGLE_POINTS);
    if (good_matches.size() < 4) {
        std::cerr << "only " << good_matches.size() << " good matches, need at least 4 for a homography\n";
        return 1;
    }

    std::vector<cv::Point2f> obj, scene;
    for (const auto& m : good_matches) {
        obj.push_back(keypoints_object[m.queryIdx].pt);
        scene.push_back(keypoints_scene[m.trainIdx].pt);
    }
    cv::Mat mask;
    cv::Mat H = cv::findHomography(obj, scene, cv::RANSAC, 3, mask);

    std::vector<cv::Point2f> obj_corners(4), scene_corners(4);
    obj_corners[0] = cv::Point2f(0, 0);
    obj_corners[1] = cv::Point2f(static_cast<float>(img_object.cols), 0);
    obj_corners[2] = cv::Point2f(static_cast<float>(img_object.cols), static_cast<float>(img_object.rows));
    obj_corners[3] = cv::Point2f(0, static_cast<float>(img_object.rows));
    cv::perspectiveTransform(obj_corners, scene_corners, H);
    // the scene is drawn to the right of the object in img_matches
    cv::Point2f shift(static_cast<float>(img_object.cols), 0);
    for (int i = 0; i < 4; ++i)
        cv::line(img_matches, scene_corners[i] + shift, scene_corners[(i + 1) % 4] + shift, cv::Scalar(0, 255, 0), 4);

    std::cout << name << ": " << good_matches.size() << " good matches, " << cv::countNonZero(mask)
              << " RANSAC inliers\n";
    std::printf("object corners in the scene:");
    for (const auto& c : scene_corners) std::printf(" (%.0f, %.0f)", c.x, c.y);
    std::printf("\n");
    std::fflush(stdout);
    ex4::show("Good Matches & Object detection", img_matches, "task1_2f_homography_" + name + ".png", args.headless);
    if (!args.headless) cv::waitKey();
    return 0;
}
