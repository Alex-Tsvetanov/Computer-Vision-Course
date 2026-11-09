// Task 2.1: find contours in an image.
// https://docs.opencv.org/4.8.0/df/d0d/tutorial_find_contours.html
#include "common.hpp"

namespace {

cv::Mat src_gray;
int thresh = 100;
cv::RNG rng(12345);

cv::Mat findContoursDrawing(int threshold, size_t* count) {
    // Detect edges using Canny
    cv::Mat canny_output;
    cv::Canny(src_gray, canny_output, threshold, threshold * 2);

    // Find contours
    std::vector<std::vector<cv::Point>> contours;
    std::vector<cv::Vec4i> hierarchy;
    cv::findContours(canny_output, contours, hierarchy, cv::RETR_TREE, cv::CHAIN_APPROX_SIMPLE);

    // Draw contours
    cv::Mat drawing = cv::Mat::zeros(canny_output.size(), CV_8UC3);
    for (size_t i = 0; i < contours.size(); i++) {
        cv::Scalar color = cv::Scalar(rng.uniform(0, 256), rng.uniform(0, 256), rng.uniform(0, 256));
        cv::drawContours(drawing, contours, (int)i, color, 2, cv::LINE_8, hierarchy, 0);
    }
    if (count) *count = contours.size();
    return drawing;
}

void thresh_callback(int, void*) { cv::imshow("Contours", findContoursDrawing(thresh, nullptr)); }

}  // namespace

int main(int argc, char** argv) {
    ex2::Args args(argc, argv, "HappyFish.jpg");
    thresh = args.getInt("thresh", 100);

    cv::Mat src = ex2::load(args.image);
    // Convert image to gray and blur it
    cv::cvtColor(src, src_gray, cv::COLOR_BGR2GRAY);
    cv::blur(src_gray, src_gray, cv::Size(3, 3));
    const char* source_window = "Source";
    ex2::show(source_window, src, "task2_1_source.png", args.headless);

    size_t n = 0;
    cv::Mat drawing = findContoursDrawing(thresh, &n);
    std::cout << "Canny threshold " << thresh << ": " << n << " contours\n";
    ex2::show("Contours", drawing, "task2_1_contours.png", args.headless);
    if (args.headless) return 0;

    const int max_thresh = 255;
    cv::createTrackbar("Canny thresh:", source_window, &thresh, max_thresh, thresh_callback);
    cv::waitKey();
    return 0;
}
