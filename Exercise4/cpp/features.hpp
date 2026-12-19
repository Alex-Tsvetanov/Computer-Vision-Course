// Feature detectors used in task 1.2 (SURF from the tutorials is non-free, so SIFT/ORB/AKAZE stand in).
#pragma once

#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include <opencv2/features2d.hpp>
#include <opencv2/flann.hpp>

namespace ex4 {

const std::vector<std::string> kDetectors = {"sift", "orb", "akaze"};

// Detector/descriptor by name and the matcher norm that fits its descriptors.
inline cv::Ptr<cv::Feature2D> createDetector(const std::string& name, int& norm) {
    if (name == "sift") { norm = cv::NORM_L2; return cv::SIFT::create(); }
    if (name == "orb") { norm = cv::NORM_HAMMING; return cv::ORB::create(1000); }
    if (name == "akaze") { norm = cv::NORM_HAMMING; return cv::AKAZE::create(); }
    std::cerr << "unknown detector: " << name << " (sift, orb or akaze)\n";
    std::exit(2);
}

// FLANN for float descriptors (KD-tree); an LSH index for the binary ORB/AKAZE descriptors.
inline cv::Ptr<cv::DescriptorMatcher> flannMatcher(int norm) {
    if (norm == cv::NORM_L2) return cv::DescriptorMatcher::create(cv::DescriptorMatcher::FLANNBASED);
    return cv::makePtr<cv::FlannBasedMatcher>(cv::makePtr<cv::flann::LshIndexParams>(6, 12, 1));
}

// Lowe's ratio test: keep the best match only if d1 < ratio * d2.
inline std::vector<cv::DMatch> ratioTest(const std::vector<std::vector<cv::DMatch>>& knn, float ratio) {
    std::vector<cv::DMatch> good;
    for (const auto& m : knn)
        if (m.size() == 2 && m[0].distance < ratio * m[1].distance) good.push_back(m[0]);
    return good;
}

}  // namespace ex4
