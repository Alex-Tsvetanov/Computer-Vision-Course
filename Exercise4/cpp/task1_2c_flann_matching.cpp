// Task 1.2c: feature matching with FLANN and Lowe's ratio test.
//
// https://docs.opencv.org/4.8.0/d5/d6f/tutorial_feature_flann_matcher.html
// (the matching step between the description and homography tutorials). knnMatch with k = 2 and
// keep a match only if it is clearly better than the second best: d1 < ratio * d2 (ratio 0.7).
// SIFT replaces SURF; for the binary ORB/AKAZE descriptors FLANN uses an LSH index.
//
// Usage (same as task1_2c_flann_matching.py): [image] [scene] [--detector sift|orb|akaze] [--ratio R]
#include "common.hpp"
#include "features.hpp"

int main(int argc, char** argv) {
    ex4::Args args(argc, argv, "box.png");
    std::string image = args.positional.size() > 0 ? args.positional[0] : "box.png";
    std::string scene = args.positional.size() > 1 ? args.positional[1] : "box_in_scene.png";
    std::string name = args.get("detector", "sift");
    const float ratio = static_cast<float>(args.getDouble("ratio", 0.7));

    cv::Mat img1 = ex4::load(image, cv::IMREAD_GRAYSCALE);
    cv::Mat img2 = ex4::load(scene, cv::IMREAD_GRAYSCALE);
    int norm;
    cv::Ptr<cv::Feature2D> detector = ex4::createDetector(name, norm);
    std::vector<cv::KeyPoint> keypoints1, keypoints2;
    cv::Mat descriptors1, descriptors2;
    detector->detectAndCompute(img1, cv::noArray(), keypoints1, descriptors1);
    detector->detectAndCompute(img2, cv::noArray(), keypoints2, descriptors2);

    std::vector<std::vector<cv::DMatch>> knn_matches;
    ex4::flannMatcher(norm)->knnMatch(descriptors1, descriptors2, knn_matches, 2);
    std::vector<cv::DMatch> good_matches = ex4::ratioTest(knn_matches, ratio);
    std::cout << name << ": " << knn_matches.size() << " knn matches, " << good_matches.size()
              << " pass the ratio test " << ratio << "\n";

    cv::Mat img_matches;
    cv::drawMatches(img1, keypoints1, img2, keypoints2, good_matches, img_matches, cv::Scalar(0, 255, 0),
                    cv::Scalar(255, 0, 0), std::vector<char>(), cv::DrawMatchesFlags::NOT_DRAW_SINGLE_POINTS);
    ex4::show("Good Matches", img_matches, "task1_2c_flann_matches_" + name + ".png", args.headless);
    if (!args.headless) cv::waitKey();
    return 0;
}
