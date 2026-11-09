// Task 2.3: rotated bounding rectangles and fitted ellipses of contours.
// https://docs.opencv.org/4.8.0/de/d62/tutorial_bounding_rotated_ellipses.html
#include "common.hpp"

namespace {

cv::Mat src_gray;
int thresh = 100;
cv::RNG rng(12345);

cv::Mat rotatedShapes(int threshold, size_t* count) {
    cv::Mat canny_output;
    cv::Canny(src_gray, canny_output, threshold, threshold * 2);

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(canny_output, contours, cv::RETR_TREE, cv::CHAIN_APPROX_SIMPLE);

    // Find the rotated rectangles and ellipses for each contour
    std::vector<cv::RotatedRect> minRect(contours.size());
    std::vector<cv::RotatedRect> minEllipse(contours.size());
    for (size_t i = 0; i < contours.size(); i++) {
        minRect[i] = cv::minAreaRect(contours[i]);
        if (contours[i].size() > 5) minEllipse[i] = cv::fitEllipse(contours[i]);
    }

    // Draw contours + rotated rects + ellipses
    cv::Mat drawing = cv::Mat::zeros(canny_output.size(), CV_8UC3);
    for (size_t i = 0; i < contours.size(); i++) {
        cv::Scalar color = cv::Scalar(rng.uniform(0, 256), rng.uniform(0, 256), rng.uniform(0, 256));
        // contour
        cv::drawContours(drawing, contours, (int)i, color);
        // ellipse
        if (contours[i].size() > 5) cv::ellipse(drawing, minEllipse[i], color, 2);
        // rotated rectangle
        cv::Point2f rect_points[4];
        minRect[i].points(rect_points);
        for (int j = 0; j < 4; j++) cv::line(drawing, rect_points[j], rect_points[(j + 1) % 4], color);
    }
    if (count) *count = contours.size();
    return drawing;
}

void thresh_callback(int, void*) { cv::imshow("Contours", rotatedShapes(thresh, nullptr)); }

}  // namespace

int main(int argc, char** argv) {
    ex2::Args args(argc, argv, "stuff.jpg");
    thresh = args.getInt("thresh", 100);

    cv::Mat src = ex2::load(args.image);
    // Convert image to gray and blur it
    cv::cvtColor(src, src_gray, cv::COLOR_BGR2GRAY);
    cv::blur(src_gray, src_gray, cv::Size(3, 3));
    const char* source_window = "Source";
    ex2::show(source_window, src, "task2_3_source.png", args.headless);

    size_t n = 0;
    cv::Mat drawing = rotatedShapes(thresh, &n);
    std::cout << "Canny threshold " << thresh << ": " << n << " contours\n";
    ex2::show("Contours", drawing, "task2_3_rotated_rects_ellipses.png", args.headless);
    if (args.headless) return 0;

    const int max_thresh = 255;
    cv::createTrackbar("Canny thresh:", source_window, &thresh, max_thresh, thresh_callback);
    cv::waitKey();
    return 0;
}
