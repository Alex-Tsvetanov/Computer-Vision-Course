// Task 1.1b: Shi-Tomasi corner detector (goodFeaturesToTrack).
//
// https://docs.opencv.org/4.8.0/d8/dd8/tutorial_good_features_to_track.html
// qualityLevel 0.01, minDistance 10, blockSize 3, gradientSize 3, no Harris; the trackbar sets maxCorners.
//
// Options (same as task1_1b_shi_tomasi.py):
//   --max-corners N   maximum number of corners (default 23)
#include <cstdio>

#include "common.hpp"

namespace {

const char* kSourceWindow = "Image";
const int kMaxTrackbar = 100;
cv::Mat src, src_gray;
cv::RNG rng(12345);

cv::Mat goodFeatures(int maxCorners, std::vector<cv::Point2f>& corners) {
    maxCorners = std::max(maxCorners, 1);
    double qualityLevel = 0.01, minDistance = 10, k = 0.04;
    int blockSize = 3, gradientSize = 3;
    bool useHarrisDetector = false;
    cv::goodFeaturesToTrack(src_gray, corners, maxCorners, qualityLevel, minDistance, cv::Mat(), blockSize,
                            gradientSize, useHarrisDetector, k);
    cv::Mat copy = src.clone();
    for (const auto& c : corners)
        cv::circle(copy, c, 4, cv::Scalar(rng.uniform(0, 256), rng.uniform(0, 256), rng.uniform(0, 256)), cv::FILLED);
    return copy;
}

void goodFeaturesToTrack_Demo(int maxCorners, void*) {
    std::vector<cv::Point2f> corners;
    cv::Mat copy = goodFeatures(maxCorners, corners);
    std::cout << "** Number of corners detected: " << corners.size() << "\n";
    cv::imshow(kSourceWindow, copy);
}

}  // namespace

int main(int argc, char** argv) {
    ex4::Args args(argc, argv, "pic3.png");
    int maxCorners = args.getInt("max-corners", 23);
    src = ex4::load(args.image);
    cv::cvtColor(src, src_gray, cv::COLOR_BGR2GRAY);

    std::vector<cv::Point2f> corners;
    cv::Mat copy = goodFeatures(maxCorners, corners);
    std::cout << ex4::stem(args.image) << ": number of corners detected: " << corners.size() << "\n";
    for (size_t i = 0; i < std::min<size_t>(5, corners.size()); ++i)
        std::printf("  (%.0f, %.0f)\n", corners[i].x, corners[i].y);
    std::fflush(stdout);
    ex4::show(kSourceWindow, copy, "task1_1b_shi_tomasi_" + std::to_string(maxCorners) + ".png", args.headless);
    if (args.headless) return 0;

    cv::createTrackbar("Max corners:", kSourceWindow, nullptr, kMaxTrackbar, goodFeaturesToTrack_Demo);
    cv::setTrackbarPos("Max corners:", kSourceWindow, maxCorners);
    cv::waitKey();
    return 0;
}
