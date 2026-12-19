// Task 1.2b: feature description and brute-force matching.
//
// https://docs.opencv.org/4.8.0/d5/dde/tutorial_feature_description.html
// detectAndCompute on both images, BFMatcher::match (best match for every descriptor, no filtering),
// drawMatches. SIFT (NORM_L2) replaces the non-free SURF; ORB/AKAZE use NORM_HAMMING.
//
// Usage (same as task1_2b_feature_description.py): [image] [scene] [--detector sift|orb|akaze]
#include "common.hpp"
#include "features.hpp"

int main(int argc, char** argv) {
    ex4::Args args(argc, argv, "box.png");
    std::string image = args.positional.size() > 0 ? args.positional[0] : "box.png";
    std::string scene = args.positional.size() > 1 ? args.positional[1] : "box_in_scene.png";
    std::string name = args.get("detector", "sift");

    cv::Mat img1 = ex4::load(image, cv::IMREAD_GRAYSCALE);
    cv::Mat img2 = ex4::load(scene, cv::IMREAD_GRAYSCALE);
    int norm;
    cv::Ptr<cv::Feature2D> detector = ex4::createDetector(name, norm);
    std::vector<cv::KeyPoint> keypoints1, keypoints2;
    cv::Mat descriptors1, descriptors2;
    detector->detectAndCompute(img1, cv::noArray(), keypoints1, descriptors1);
    detector->detectAndCompute(img2, cv::noArray(), keypoints2, descriptors2);

    cv::Ptr<cv::DescriptorMatcher> matcher = cv::BFMatcher::create(norm);
    std::vector<cv::DMatch> matches;
    matcher->match(descriptors1, descriptors2, matches);
    std::cout << name << ": " << keypoints1.size() << " + " << keypoints2.size() << " keypoints, " << matches.size()
              << " matches (descriptor size " << descriptors1.cols << ", "
              << (descriptors1.depth() == CV_32F ? "float32" : "uint8") << ")\n";

    cv::Mat img_matches;
    cv::drawMatches(img1, keypoints1, img2, keypoints2, matches, img_matches);
    ex4::show("Matches", img_matches, "task1_2b_bf_matches_" + name + ".png", args.headless);
    if (!args.headless) cv::waitKey();
    return 0;
}
