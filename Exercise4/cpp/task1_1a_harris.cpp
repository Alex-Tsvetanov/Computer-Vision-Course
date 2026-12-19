// Task 1.1a: Harris corner detector.
//
// https://docs.opencv.org/4.8.0/d4/d7d/tutorial_harris_detector.html
// cornerHarris(blockSize 2, apertureSize 3, k 0.04), normalized to 0..255; every pixel whose
// response is above the threshold is a corner and gets a circle.
//
// Options (same as task1_1a_harris.py):
//   --thresh N   threshold on the normalized response (default 200)
#include "common.hpp"

namespace {

const char* kSourceWindow = "Source image";
const char* kCornersWindow = "Corners detected";
const int kMaxThresh = 255;
cv::Mat src, src_gray;

int harris(int thresh, cv::Mat& dst_norm_scaled, cv::Mat& on_src) {
    const int blockSize = 2, apertureSize = 3;
    const double k = 0.04;
    cv::Mat dst = cv::Mat::zeros(src.size(), CV_32FC1), dst_norm;
    cv::cornerHarris(src_gray, dst, blockSize, apertureSize, k);
    cv::normalize(dst, dst_norm, 0, 255, cv::NORM_MINMAX, CV_32FC1, cv::Mat());
    cv::convertScaleAbs(dst_norm, dst_norm_scaled);
    on_src = src.clone();
    int n = 0;
    for (int i = 0; i < dst_norm.rows; i++)
        for (int j = 0; j < dst_norm.cols; j++)
            if (static_cast<int>(dst_norm.at<float>(i, j)) > thresh) {
                cv::circle(dst_norm_scaled, cv::Point(j, i), 5, cv::Scalar(0), 2, 8, 0);
                cv::circle(on_src, cv::Point(j, i), 5, cv::Scalar(0, 0, 255), 2, 8, 0);
                ++n;
            }
    return n;
}

void cornerHarris_demo(int thresh, void*) {
    cv::Mat response, on_src;
    harris(thresh, response, on_src);
    cv::imshow(kCornersWindow, response);
    cv::imshow("Corners on the image", on_src);
}

}  // namespace

int main(int argc, char** argv) {
    ex4::Args args(argc, argv, "building.jpg");
    int thresh = args.getInt("thresh", 200);
    src = ex4::load(args.image);
    cv::cvtColor(src, src_gray, cv::COLOR_BGR2GRAY);

    cv::Mat response, on_src;
    int n = harris(thresh, response, on_src);
    std::cout << ex4::stem(args.image) << ": " << n << " Harris corners above " << thresh << "\n";
    ex4::save("task1_1a_harris_response.png", response);
    ex4::save("task1_1a_harris_corners.png", on_src);
    if (args.headless) return 0;

    cv::namedWindow(kSourceWindow);
    cv::createTrackbar("Threshold: ", kSourceWindow, nullptr, kMaxThresh, cornerHarris_demo);
    cv::setTrackbarPos("Threshold: ", kSourceWindow, thresh);
    cv::imshow(kSourceWindow, src);
    cornerHarris_demo(thresh, nullptr);
    cv::waitKey();
    return 0;
}
