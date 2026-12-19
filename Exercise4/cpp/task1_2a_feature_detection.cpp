// Task 1.2a: feature detection.
//
// https://docs.opencv.org/4.8.0/d7/d66/tutorial_feature_detection.html
// The tutorial uses SURF (minHessian 400), which is patented and only in the non-free contrib build,
// so SIFT, ORB and AKAZE are used instead. Keypoints are drawn with drawKeypoints.
//
// Options (same as task1_2a_feature_detection.py):
//   --detector sift|orb|akaze|all   (default all)
#include "common.hpp"
#include "features.hpp"

int main(int argc, char** argv) {
    ex4::Args args(argc, argv, "box.png");
    std::string which = args.get("detector", "all");
    cv::Mat src = ex4::load(args.image, cv::IMREAD_GRAYSCALE);

    std::vector<std::string> names = which == "all" ? ex4::kDetectors : std::vector<std::string>{which};
    for (const auto& name : names) {
        int norm;
        cv::Ptr<cv::Feature2D> detector = ex4::createDetector(name, norm);
        std::vector<cv::KeyPoint> keypoints;
        detector->detect(src, keypoints);
        std::cout << name << ": " << keypoints.size() << " keypoints\n";
        cv::Mat img_keypoints, rich;
        cv::drawKeypoints(src, keypoints, img_keypoints);
        ex4::show("Keypoints (" + name + ")", img_keypoints, "task1_2a_keypoints_" + name + ".png", args.headless);
        cv::drawKeypoints(src, keypoints, rich, cv::Scalar::all(-1), cv::DrawMatchesFlags::DRAW_RICH_KEYPOINTS);
        ex4::save("task1_2a_keypoints_" + name + "_rich.png", rich);
    }
    if (!args.headless) cv::waitKey();
    return 0;
}
