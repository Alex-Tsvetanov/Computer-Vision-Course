// Task 1.2d: AKAZE local features matching.
//
// https://docs.opencv.org/4.8.0/db/d70/tutorial_akaze_matching.html
// graf1 / graf3 from the Oxford affine set (https://www.robots.ox.ac.uk/~vgg/data/affine) and the
// ground-truth homography H1to3p.xml. AKAZE keypoints, brute-force Hamming knnMatch, ratio test 0.8;
// a match is an inlier if the homography maps the first keypoint within 2.5 px of the second.
//
// Usage (same as task1_2d_akaze_matching.py): [image1] [image2] [homography.xml]
#include <cstdio>

#include <opencv2/features2d.hpp>

#include "common.hpp"

namespace {
const float inlier_threshold = 2.5f;  // Distance threshold to identify inliers with homography check
const float nn_match_ratio = 0.8f;    // Nearest neighbor matching ratio
}  // namespace

int main(int argc, char** argv) {
    ex4::Args args(argc, argv, "graf1.png");
    const auto& pos = args.positional;
    cv::Mat img1 = ex4::load(pos.size() > 0 ? pos[0] : "graf1.png", cv::IMREAD_GRAYSCALE);
    cv::Mat img2 = ex4::load(pos.size() > 1 ? pos[1] : "graf3.png", cv::IMREAD_GRAYSCALE);
    cv::Mat homography;
    cv::FileStorage fs(ex4::dataPath(pos.size() > 2 ? pos[2] : "H1to3p.xml"), cv::FileStorage::READ);
    fs.getFirstTopLevelNode() >> homography;

    std::vector<cv::KeyPoint> kpts1, kpts2;
    cv::Mat desc1, desc2;
    cv::Ptr<cv::AKAZE> akaze = cv::AKAZE::create();
    akaze->detectAndCompute(img1, cv::noArray(), kpts1, desc1);
    akaze->detectAndCompute(img2, cv::noArray(), kpts2, desc2);

    cv::BFMatcher matcher(cv::NORM_HAMMING);
    std::vector<std::vector<cv::DMatch>> nn_matches;
    matcher.knnMatch(desc1, desc2, nn_matches, 2);

    std::vector<cv::KeyPoint> matched1, matched2;
    for (size_t i = 0; i < nn_matches.size(); i++) {
        cv::DMatch first = nn_matches[i][0];
        float dist1 = nn_matches[i][0].distance;
        float dist2 = nn_matches[i][1].distance;
        if (dist1 < nn_match_ratio * dist2) {
            matched1.push_back(kpts1[first.queryIdx]);
            matched2.push_back(kpts2[first.trainIdx]);
        }
    }

    std::vector<cv::DMatch> good_matches;
    std::vector<cv::KeyPoint> inliers1, inliers2;
    for (size_t i = 0; i < matched1.size(); i++) {
        cv::Mat col = cv::Mat::ones(3, 1, CV_64F);
        col.at<double>(0) = matched1[i].pt.x;
        col.at<double>(1) = matched1[i].pt.y;
        col = homography * col;
        col /= col.at<double>(2);
        double dist = std::sqrt(std::pow(col.at<double>(0) - matched2[i].pt.x, 2) +
                                std::pow(col.at<double>(1) - matched2[i].pt.y, 2));
        if (dist < inlier_threshold) {
            int new_i = static_cast<int>(inliers1.size());
            inliers1.push_back(matched1[i]);
            inliers2.push_back(matched2[i]);
            good_matches.push_back(cv::DMatch(new_i, new_i, 0));
        }
    }

    cv::Mat res;
    cv::drawMatches(img1, inliers1, img2, inliers2, good_matches, res);
    ex4::show("result", res, "task1_2d_akaze_result.png", args.headless);

    double inlier_ratio = inliers1.size() / static_cast<double>(matched1.size());
    std::cout << "A-KAZE Matching Results" << "\n";
    std::cout << "*******************************" << "\n";
    std::cout << "# Keypoints 1:                        \t " << kpts1.size() << "\n";
    std::cout << "# Keypoints 2:                        \t " << kpts2.size() << "\n";
    std::cout << "# Matches:                            \t " << matched1.size() << "\n";
    std::cout << "# Inliers:                            \t " << inliers1.size() << "\n";
    std::printf("# Inliers Ratio:                      \t %.4f\n", inlier_ratio);
    if (!args.headless) cv::waitKey();
    return 0;
}
