// Task 5: edge detection with the Canny detector.
// https://docs.opencv.org/4.8.0/da/d5c/tutorial_canny_detector.html
#include "common.hpp"

namespace {

const int MAX_LOW_THRESHOLD = 100;
const int RATIO = 3;
const int KERNEL_SIZE = 3;
const char* WINDOW = "Edge Map";

cv::Mat src, src_gray;
int lowThreshold = 50;

cv::Mat cannyThreshold(int low) {
    cv::Mat detected_edges, dst;
    cv::blur(src_gray, detected_edges, cv::Size(3, 3));
    cv::Canny(detected_edges, detected_edges, low, low * RATIO, KERNEL_SIZE);
    dst.create(src.size(), src.type());
    dst = cv::Scalar::all(0);
    src.copyTo(dst, detected_edges);
    return dst;
}

void onTrackbar(int, void*) { cv::imshow(WINDOW, cannyThreshold(lowThreshold)); }

}  // namespace

int main(int argc, char** argv) {
    ex1::Args args(argc, argv, "lena.jpg");
    lowThreshold = args.getInt("low", 50);

    src = ex1::load(args.image);
    cv::cvtColor(src, src_gray, cv::COLOR_BGR2GRAY);

    for (int low : {20, lowThreshold, 80})
        ex1::save("task5_canny_low" + std::to_string(low) + ".png", cannyThreshold(low));
    cv::Mat js;  // JS tutorial: cv.Canny(src, dst, 50, 100, 3, false)
    cv::Canny(src_gray, js, 50, 100, 3, false);
    ex1::save("task5_canny_js_50_100.png", js);

    if (args.headless) return 0;

    cv::namedWindow(WINDOW, cv::WINDOW_AUTOSIZE);
    cv::createTrackbar("Min Threshold:", WINDOW, &lowThreshold, MAX_LOW_THRESHOLD, onTrackbar);
    onTrackbar(0, nullptr);
    cv::waitKey(0);
    return 0;
}
